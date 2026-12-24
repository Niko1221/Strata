# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1)

Hakua permet d’exécuter des modèles d’IA sur votre PC. Choisissez le modèle et le processeur graphique dans **Models**. Consultez la mémoire utilisée et l’historique des requêtes dans **Monitor**.

## Installation sous Windows

1. Téléchargez le programme d’installation ou l’archive ZIP portable ainsi que `SHA256SUMS` depuis la page de la version. Cette préversion est distribuée sans signature numérique.
2. Ouvrez PowerShell dans le dossier de téléchargement. Exécutez `Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256` et comparez toute l’empreinte avec celle de `SHA256SUMS`. Pour le ZIP, remplacez le nom du fichier.
3. Lancez le programme d’installation ou extrayez le ZIP dans un nouveau dossier et ouvrez `strata-desktop.exe`. Les poids des modèles sont à télécharger séparément. Vérifiez d’abord la [configuration requise](docs/AI_REFERENCE.md).

## Première utilisation

Dans **Chat → + → Take a photo**, prenez une photo pour la joindre au format JPEG. Pour poser une question sur l’image, sélectionnez un modèle capable de l’analyser. **Serving** permet de connecter d’autres applications. Conservez `127.0.0.1` pour un accès limité au PC.

Les tests du navigateur vérifient cinq écrans. Les performances d’inférence font l’objet de tests distincts. La prise en charge de GLM-5.4 et de DFlash2 reste expérimentale.

[Modèles](docs/MODELS.md) · [Plusieurs GPU](docs/MULTI_GPU.md) · [Terminal](docs/TERMINAL_LAUNCH.md) · [Dépannage](docs/TROUBLESHOOTING.md) · [Licence](LICENSE)
