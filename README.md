# EBS-D Radar — منصة بحث تداول العملات الرقمية Spot والأسهم الأمريكية

منصة بحث تداول منهجية قابلة للتحقق وإعادة الإنتاج (شراء فقط دون رافعة أو بيع على المكشوف في المرحلة الأولى)، بواجهة عربية مختصرة، تعتمد على بيانات تاريخية موثقة واختبارات خارج العينة (`Walk-Forward` + `Final Holdout` مستقل) ومتابعة تجريبية (`Paper Trading`) غير قابلة للتعديل بأثر رجعي.

---

## التشغيل السريع

```bash
cd /home/antigravity/ebs_d_radar
pip install -r requirements.txt

# 1. جلب وتدقيق البيانات الحقيقية (Binance Spot + Yahoo Finance)
PYTHONPATH=src python3 -m ebs_radar.cli fetch

# 2. تشغيل الاختبارات التاريخية وتوليد التقارير القابلة لإعادة الإنتاج
PYTHONPATH=src python3 -m ebs_radar.cli backtest

# 3. مسح آخر شمعة مغلقة وتحديث سجل المتابعة التجريبية (Paper Trading)
PYTHONPATH=src python3 -m ebs_radar.cli scan

# 4. تشغيل الواجهة العربية (FastAPI)
PYTHONPATH=src python3 -m ebs_radar.cli serve --port 8080
```

لتشغيل الاختبارات الآلية (عدم تسرب المستقبل، افتراض الوقف المحافظ، التوزيعات، عدم قابلية تعديل سجل الإشارات، ومفتاح الإيقاف التلقائي):
```bash
PYTHONPATH=src pytest -v
```

---

## الملفات والوثائق الرئيسية

- [`config.yaml`](config.yaml): إعدادات رأس المال الافتراضية المؤقتة، التكاليف، تقسيمات الفترات، معايير القبول، وحدود الإيقاف التلقائي.
- [`docs/HYPOTHESES.md`](docs/HYPOTHESES.md): الفرضيات المسجلة مسبقًا ونطاقات المعلمات ومعايير القبول قبل التشغيل.
- [`docs/ASSUMPTIONS_AND_LIMITATIONS.md`](docs/ASSUMPTIONS_AND_LIMITATIONS.md): سجل الافتراضات المؤقتة والقيود المنهجية وتحيز البقاء.
- [`reports/backtest_report.md`](reports/backtest_report.md) و [`reports/backtest_report.json`](reports/backtest_report.json): تقرير الاختبارات التاريخية القابل لإعادة الإنتاج.
- [`reports/experiment_log.json`](reports/experiment_log.json): سجل جميع التجارب (48 تجربة) وأثر تعدد الاختبارات (`DSR` و `BH-FDR`).
- [`reports/data_audit.json`](reports/data_audit.json): سجل فحص جودة البيانات والتغطية والتحديث.
- [`.env.example`](.env.example): قالب المفاتيح الخارجية (يعمل النظام بدون أي مفاتيح، وأي ربط مستقبلي يبقى للقراءة فقط وخارج ملفات المشروع).
