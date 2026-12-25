# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

Exécutez un modèle d'IA sur votre PC, posez vos questions dans **Chat** et suivez l'utilisation de la mémoire et la vitesse de génération dans **Monitor**. D'autres applications peuvent s'y connecter via l'API locale compatible avec OpenAI ou Anthropic.

[Téléchargements](https://github.com/zapabob/Strata/releases) · [Notes de la version préliminaire v0.14.1](_docs/RELEASE_NOTES_v0.14.1.md) · [Dépannage](docs/TROUBLESHOOTING.md)

## Choisir un paquet Windows x64

L'aperçu de bureau v0.14.1 n'est pas signé. Sauvegardez vos discussions et vos réglages avant la mise à jour. Consultez d'abord la [configuration matérielle requise](docs/AI_REFERENCE.md) et la [taille des modèles](docs/MODELS.md). Le ZIP All-in-One contient les moteurs CUDA 13.5 Flash Next et Q4 Lite pour les GPU NVIDIA. Installez le pilote GPU séparément. Tous les paquets demandent un téléchargement de modèle distinct.

| Paquet | Démarrage |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | Extrayez tout dans un chemin local court, fermez Strata et exécutez `Start-Strata.cmd`. |
| `Strata-0.14.1-windows-x64-setup.exe` | Exécutez le programme d'installation pour votre compte Windows, puis ouvrez Strata. |
| `Strata-0.14.1-windows-x64-portable.zip` | Extrayez le ZIP dans un nouveau dossier et ouvrez `Strata\strata-desktop.exe`. |

Avant d'ouvrir un paquet, téléchargez `SHA256SUMS` depuis la même version. Dans PowerShell, exécutez la commande correspondante dans votre dossier de téléchargement et comparez la valeur **Hash** complète à la ligne portant ce nom de fichier.

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64

Les paquets Ubuntu ne font pas partie de la version v0.14.1 ; compilez-les sur Ubuntu 24.04 avec `tools/release/build_ubuntu.py`. Une archive All-in-One Ubuntu contient l'interface dans le navigateur, Node, Control et les deux moteurs CUDA 13.5. Installez un pilote NVIDIA compatible et téléchargez l'archive et `SHA256SUMS` depuis la même version. Exécutez ces commandes dans votre dossier de téléchargement.

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

Ouvrez `http://127.0.0.1:8791` sur ce PC. Laissez le terminal ouvert pendant l'utilisation de Strata. Appuyez sur Ctrl+C dans ce terminal pour arrêter le serveur. Téléchargez le modèle séparément.

## Démarrer une conversation

1. Avec le programme d'installation autonome ou le ZIP portable, ouvrez **Settings → Update engine** pour obtenir le moteur adapté à votre GPU. Dans toutes les éditions, choisissez un modèle compatible dans **Models**. Utilisez **Settings** pour ajuster les préférences du modèle ou [répartir le travail entre plusieurs GPU](docs/MULTI_GPU.md).
2. Dans **Chat**, envoyez une courte demande. Pour les questions sur une image, choisissez un modèle de vision et sélectionnez **+ → Take a photo**. Attendez l'aperçu avant d'appuyer sur **Capture**. Si la caméra échoue, essayez **Flip camera**. La photo est jointe au format JPEG.
3. Consultez **Monitor** pour l'utilisation de la mémoire et l'historique des requêtes. Pour connecter une autre application, ouvrez **Serving** et copiez le point d'accès. Gardez `127.0.0.1` pour limiter l'accès à ce PC.

## Exécuter les tests de régression de l'interface

Utilisez Node 24.22.3 et Edge ou Chromium. Dans `app/host`, exécutez les commandes suivantes dans PowerShell.

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

Laissez l'hôte en cours d'exécution. Dans un autre terminal ouvert dans `app/host`, exécutez `node scripts/pw-real-e2e.mjs`. Définissez `STRATA_URL` si l'hôte utilise une autre adresse que `http://127.0.0.1:8791`.

Playwright vérifie Chat, Models, Settings, Monitor et Serving, ainsi que le chat Hakua et la capture par caméra avec un flux vidéo simulé. L'inférence réelle sur GPU demande une validation distincte. Consultez les [tests CUDA expérimentaux pour GLM-5.4](engine/tests/glm54/README.md). La seule inspection d'un paquet DFlash2 ne vérifie pas le décodage spéculatif.

[Terminal](docs/TERMINAL_LAUNCH.md) · [Installation depuis les sources](docs/SOURCE_INSTALL.md) · [Strata d'origine](https://github.com/Niko1221/Strata) · [Licence MIT](LICENSE)

Les licences des modèles s'appliquent séparément.
