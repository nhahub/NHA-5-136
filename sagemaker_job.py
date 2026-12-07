"""Train the active-learning model as a SageMaker Training Job and serve it
from a SageMaker real-time endpoint (scikit-learn container, script mode).

Runs on the SageMaker notebook instance, so boto3 uses its execution role.
"""
import csv
import io
import json
import os
import tarfile
import threading
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

REGION = os.environ.get("AWS_REGION", "us-east-1")
IMAGE = os.environ.get(
    "SM_IMAGE", f"683313688378.dkr.ecr.{REGION}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3")
TRAIN_INSTANCE = os.environ.get("SM_TRAIN_INSTANCE", "ml.m5.large")
ENDPOINT_INSTANCE = os.environ.get("SM_ENDPOINT_INSTANCE", "ml.m5.large")
ENDPOINT = os.environ.get("SM_ENDPOINT", "al-platform-endpoint")
DATA_FILES = ["texts_train.json", "texts_test.json", "y_test.npy", "labels.json"]

_lock = threading.Lock()


class SageMakerRunner:
    def __init__(self, data_dir: Path, src_dir: Path):
        self.data_dir, self.src_dir = data_dir, src_dir
        self.state_file = data_dir / "sagemaker_state.json"
        self.status = {"stage": "idle", "endpoint": ENDPOINT, "endpoint_ready": False}
        if self.state_file.exists():
            self.status.update(json.loads(self.state_file.read_text()))
            if self.status["stage"] not in ("ready", "failed", "idle"):
                self.status["stage"] = "idle"
        self._sm = self._s3 = self._rt = None

    # -- AWS clients / account info (created lazily) --
    def _clients(self):
        if self._sm is None:
            self._sm = boto3.client("sagemaker", region_name=REGION)
            self._s3 = boto3.client("s3", region_name=REGION)
            self._rt = boto3.client("sagemaker-runtime", region_name=REGION)
            ident = boto3.client("sts", region_name=REGION).get_caller_identity()
            acct = ident["Account"]
            role_name = ident["Arn"].split("/")[1]
            self.role = os.environ.get("SM_ROLE", f"arn:aws:iam::{acct}:role/{role_name}")
            self.bucket = os.environ.get("SM_BUCKET", f"sagemaker-{REGION}-{acct}")
            try:
                self._s3.head_bucket(Bucket=self.bucket)
            except ClientError:
                self._s3.create_bucket(Bucket=self.bucket)
        return self._sm, self._s3, self._rt

    def _set(self, **kw):
        self.status.update(kw)
        self.state_file.write_text(json.dumps(self.status))

    def refresh_endpoint(self):
        try:
            sm, _, _ = self._clients()
            st = sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointStatus"]
        except Exception:
            st = None
        self.status["endpoint_status"] = st
        self.status["endpoint_ready"] = st == "InService"
        return self.status

    # -- training + deployment --
    def start(self, rows):
        if not _lock.acquire(blocking=False):
            raise RuntimeError("a SageMaker job is already running")
        job = time.strftime("al-platform-%Y%m%d-%H%M%S")
        self._set(stage="uploading", job=job, n_labeled=len(rows), started=time.time(),
                  error=None, metrics=None)
        threading.Thread(target=self._run, args=(job, rows), daemon=True).start()
        return self.status

    def _run(self, job, rows):
        try:
            sm, s3, _ = self._clients()
            prefix = f"al-platform/jobs/{job}"
            for name in DATA_FILES:
                s3.upload_file(str(self.data_dir / name), self.bucket, f"{prefix}/train/{name}")
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["idx", "label"])
            w.writerows(rows)
            s3.put_object(Bucket=self.bucket, Key=f"{prefix}/train/labels.csv", Body=buf.getvalue())
            tar = io.BytesIO()
            with tarfile.open(fileobj=tar, mode="w:gz") as t:
                t.add(self.src_dir / "train.py", arcname="train.py")
            s3.put_object(Bucket=self.bucket, Key=f"{prefix}/source/sourcedir.tar.gz", Body=tar.getvalue())
            src = f"s3://{self.bucket}/{prefix}/source/sourcedir.tar.gz"

            sm.create_training_job(
                TrainingJobName=job,
                AlgorithmSpecification={"TrainingImage": IMAGE, "TrainingInputMode": "File"},
                RoleArn=self.role,
                HyperParameters={"sagemaker_program": json.dumps("train.py"),
                                 "sagemaker_submit_directory": json.dumps(src),
                                 "sagemaker_region": json.dumps(REGION),
                                 "C": "10.0"},
                InputDataConfig=[{"ChannelName": "train", "DataSource": {"S3DataSource": {
                    "S3DataType": "S3Prefix", "S3Uri": f"s3://{self.bucket}/{prefix}/train/",
                    "S3DataDistributionType": "FullyReplicated"}}}],
                OutputDataConfig={"S3OutputPath": f"s3://{self.bucket}/{prefix}/output"},
                ResourceConfig={"InstanceType": TRAIN_INSTANCE, "InstanceCount": 1, "VolumeSizeInGB": 10},
                StoppingCondition={"MaxRuntimeInSeconds": 1800},
            )
            self._set(stage="training")
            while True:
                d = sm.describe_training_job(TrainingJobName=job)
                if d["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
                    break
                self._set(stage="training", secondary=d.get("SecondaryStatus"))
                time.sleep(15)
            if d["TrainingJobStatus"] != "Completed":
                raise RuntimeError(d.get("FailureReason", d["TrainingJobStatus"]))
            model_data = d["ModelArtifacts"]["S3ModelArtifacts"]
            obj = s3.get_object(Bucket=self.bucket, Key=model_data.split(self.bucket + "/", 1)[1])
            with tarfile.open(fileobj=io.BytesIO(obj["Body"].read())) as t:
                metrics = json.load(t.extractfile("metrics.json"))
            self._set(stage="deploying", metrics=metrics, model_data=model_data,
                      billable_seconds=d.get("BillableTimeInSeconds"))

            sm.create_model(ModelName=job, ExecutionRoleArn=self.role, PrimaryContainer={
                "Image": IMAGE, "ModelDataUrl": model_data,
                "Environment": {"SAGEMAKER_PROGRAM": "train.py", "SAGEMAKER_SUBMIT_DIRECTORY": src,
                                "SAGEMAKER_REGION": REGION, "SAGEMAKER_CONTAINER_LOG_LEVEL": "20"}})
            sm.create_endpoint_config(EndpointConfigName=job, ProductionVariants=[{
                "VariantName": "AllTraffic", "ModelName": job, "InitialInstanceCount": 1,
                "InstanceType": ENDPOINT_INSTANCE}])
            try:
                sm.describe_endpoint(EndpointName=ENDPOINT)
                sm.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=job)
            except ClientError as e:
                if "Could not find" not in str(e):
                    raise
                sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=job)
            while True:
                st = sm.describe_endpoint(EndpointName=ENDPOINT)
                if st["EndpointStatus"] in ("InService", "Failed"):
                    break
                time.sleep(15)
            if st["EndpointStatus"] != "InService":
                raise RuntimeError(st.get("FailureReason", "endpoint failed"))
            self._set(stage="ready", endpoint_ready=True, endpoint_status="InService",
                      deployed_model=job, finished=time.time())
        except Exception as e:  # surfaced to the UI
            self._set(stage="failed", error=str(e)[:500], finished=time.time())
        finally:
            _lock.release()

    def predict(self, texts):
        _, _, rt = self._clients()
        r = rt.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json",
                               Body=json.dumps({"texts": texts}))
        return json.loads(r["Body"].read())
