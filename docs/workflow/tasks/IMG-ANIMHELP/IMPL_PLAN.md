# IMPL_PLAN IMG-ANIMHELP (H)

1. index.html: details «Which settings…» с семью пунктами (size/seed/motion/frames/fps/format/profile),
   кнопке Animate — data-i18n.
2. locales: 9 ключей в ru/de/fr/es/pt/ja/ko/zh/he; en.json пересобран через tools/web_i18n.py --write.
3. app.css: стили .img-help.
4. Гейты: tools/web_i18n.py rc=0; unittest serve.test_web_i18n OK; живой сервер отдаёт ключи.
