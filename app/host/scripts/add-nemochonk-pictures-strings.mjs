// 0.2.35 NemoChonk-Nano-95B-A7B: the two lines that say where pictures are read (nc03 on the processor, nc04 on the graphics card) and the tag of a size that is not offered here (nc05), in the gtui-<lang>.json family.
// node scripts/add-nemochonk-pictures-strings.mjs   (strings are added when missing; same texts as src/lib/nemochonk-pictures.ts)
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'locales');
const NB = ' ';
const add = {
  en: { nc03: 'Pictures: read on the processor (needs ~1.6 GiB RAM)', nc04: 'Pictures: read on the graphics card (uses ~1.6 GiB of video memory)', nc05: 'Not available here yet' },
  de: { nc03: 'Bilder: werden auf dem Prozessor gelesen (braucht ca. 1,6 GiB RAM)', nc04: 'Bilder: werden auf der Grafikkarte gelesen (belegt ca. 1,6 GiB Videospeicher)', nc05: 'Hier noch nicht verfügbar' },
  fr: { nc03: `Images${NB}: lues par le processeur (environ 1,6 Gio de RAM)`, nc04: `Images${NB}: lues par la carte graphique (environ 1,6 Gio de mémoire vidéo)`, nc05: 'Pas encore disponible ici' },
  es: { nc03: 'Imágenes: se leen en el procesador (necesita ~1,6 GiB de RAM)', nc04: 'Imágenes: se leen en la tarjeta gráfica (usa ~1,6 GiB de memoria de vídeo)', nc05: 'Aún no disponible aquí' },
  ru: { nc03: 'Изображения: читаются на процессоре (нужно ~1,6 ГиБ ОЗУ)', nc04: 'Изображения: читаются на видеокарте (занимает ~1,6 ГиБ видеопамяти)', nc05: 'Пока недоступно здесь' },
  pt: { nc03: 'Imagens: lidas no processador (precisa de ~1,6 GiB de RAM)', nc04: 'Imagens: lidas na placa de vídeo (usa ~1,6 GiB de memória de vídeo)', nc05: 'Ainda não disponível aqui' },
  zh: { nc03: '图片：在处理器上读取（需要约 1.6 GiB 内存）', nc04: '图片：在显卡上读取（占用约 1.6 GiB 显存）', nc05: '此处暂不可用' },
  ja: { nc03: '画像：プロセッサで読み取り（RAM 約 1.6 GiB が必要）', nc04: '画像：グラフィックスカードで読み取り（ビデオメモリ約 1.6 GiB を使用）', nc05: 'ここではまだ利用できません' },
  ko: { nc03: '이미지: 프로세서에서 읽음(RAM 약 1.6 GiB 필요)', nc04: '이미지: 그래픽 카드에서 읽음(비디오 메모리 약 1.6 GiB 사용)', nc05: '아직 여기서는 사용할 수 없음' },
  he: { nc03: 'תמונות: נקראות במעבד (דורש כ-1.6 GiB זיכרון RAM)', nc04: 'תמונות: נקראות בכרטיס המסך (תופס כ-1.6 GiB זיכרון וידאו)', nc05: 'עדיין לא זמין כאן' },
};
for (const [lang, strings] of Object.entries(add)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  for (const [k, v] of Object.entries(strings)) if (!(k in data)) data[k] = v;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
