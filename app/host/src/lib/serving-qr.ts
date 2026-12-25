import qrcode from 'qrcode-generator';
/* The QR on the Serving screen encodes a shared address only — never the API key. The SVG carries its own white
   background and black modules, so it stays scannable in both themes. */
export function servingQrSvg(url: string): string {
    const qr = qrcode(0, 'M');
    qr.addData(url);
    qr.make();
    return qr.createSvgTag({ cellSize: 4, margin: 2, scalable: true });
}