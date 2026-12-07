# تشغيل Active Learning Platform يوم المناقشة (AWS SageMaker)

## لو الـ Lab لسه شغال (نفس الـ session)
ادخل AWS Console من الـ Lab وبعدين افتح:
https://mynotebook-5tzl.notebook.us-east-1.sagemaker.aws/proxy/8000/app/

## لو الـ Lab اتقفل وبدأته من جديد (حوالي 3 دقايق + 10 دقايق للـ endpoint)
1. AWS Academy -> Machine Learning Foundations -> Sandbox environment -> **Start Lab** واستنى الدايرة تبقى خضرا -> اضغط **AWS**.
2. في الـ Console ابحث عن **SageMaker** -> Notebooks -> **MyNotebook** -> **Open Jupyter**
   (لو الـ Status مش InService اعمله Start واستنى).
3. لو ملف `al-platform.tgz` مش موجود: اضغط **Upload** وارفع ملف `al-platform.tgz` (المرفق).
4. **New -> Terminal** والصق:
   ```
   cd ~/SageMaker && mkdir -p al-platform && tar xzf al-platform.tgz -C al-platform && bash al-platform/start_platform.sh
   ```
5. في شريط العنوان امسح كل اللي بعد `.sagemaker.aws` واكتب `/proxy/8000/app/` واضغط Enter.
6. **قبل المناقشة بـ 15 دقيقة** اضغط زرار **Train on SageMaker & deploy endpoint** واستنى لحد ما يكتب "Endpoint ready"، عشان خانة تصنيف العناوين تشتغل.

## ترتيب العرض المقترح
1. السلايدز (`al-platform-slides.pptx`): الفكرة، الـ Architecture، النتايج.
2. في الموقع: اختار strategy -> Get next batch -> اعمل label لكام مثال وشوف الـ accuracy بتتحسن.
3. قسم SageMaker: وريهم الـ Training Job والـ Endpoint (ممكن كمان تفتحهم من SageMaker Console -> Training jobs / Endpoints).
4. اكتب عنوان خبر واضغط **Classify with endpoint**.
5. جدول مقارنة الـ strategies والرسم.

## نسخ احتياطية
- `al-platform.tgz` (المرفق): النسخة الجاهزة للتشغيل.
- المشروع الأصلي على جهازك: `D:\projects\al-platform` (من غير تعديلات SageMaker).
