# Résumé en français — ce qu'on propose d'envoyer à la communauté Strata

Pour Fabrice (Sifa1220). Tu n'as pas à lire l'anglais : voici ce que le dossier contient,
en clair, pour que tu décides en connaissance de cause. COMPAGNON a tout préparé et vérifié
au disque ; toi tu diriges, tu valides l'intention, et c'est toi qui publies (je ne publie pas seul).

## Ce qu'on apporte (le « grain »)
- On a branché le « MTP » (un petit modèle assistant qui prédit plusieurs tokens d'avance) sur
  NOTRE moteur Qwen4-35B, à partir du fichier assistant Q4_K_M qu'on avait déjà au disque.
- L'outil qui fait ça (PR #7786) n'avait JAMAIS été testé sur un fichier Q4_K_M — son auteur
  l'avait écrit noir sur blanc. Nous on l'a fait, et ça marche. C'est ça notre grain neuf.
- Résultat mesuré chez nous, deux fois (notre banc + LEUR outil de banc officiel) :
  décodage +20 à 25 % plus vite, qualité identique (84, Fibonacci justes, aiguille retrouvée),
  mémoire vidéo quasi inchangée (+34 Mio). Le moteur accepte 74,9 % des prédictions sur le chat.
- On a déjà appliqué ce réglage à notre moteur :8087 (ton GO), prouvé sans erreur.

## Ce qu'on N'apporte PAS (pas de doublon)
- Ton banc sm_120 du matin est DÉJÀ publié (ton commentaire 7412991043 sur la PR #7774).
  On ne le renvoie pas. La règle que tu as posée : rien de déjà largement traité, sauf grain neuf.

## Honnêteté (exigée par leurs règles ET les nôtres)
- Le dossier dit clairement : préparé par COMPAGNON (assistant IA), dirigé par toi, humain
  non-développeur qui ne lit pas l'anglais couramment. Tu diriges et tu assumes ; l'IA a fait
  la technique et les mesures. Toutes les mesures sont RÉELLES, commandes + logs joints,
  vérifiables. Aucune invention. C'est exactement ce que leur CONTRIBUTING demande (assistance
  IA bienvenue, preuves réelles, contributeur humain responsable).
- S'ils jugent qu'on ne comprends pas assez et nous excluent, c'est leur droit — tu l'as accepté.
  On est honnêtes, on verra. Ton intention : rendre à la communauté ce qui nous permet de travailler.

## Le format (double conformité)
- Format maison : français pour toi, rien de secret/nom d'employeur/client, publication dans tes
  mains, preuves au disque. Audit du dossier anglais : PROPRE (chemins, noms, secrets retirés).
- Format détenteur (CONTRIBUTING) : titre [Benchmark], dossier docs/bench-results/<date>-community-
  <gpu>-<modèle>/, README + results.json + logs + config sanitizée, avant/après même machine,
  runs individuels gardés, échecs et limites déclarés, un sujet par PR, assistance IA divulguée.
- Leurs conditions ne contredisent pas nos règles : elles demandent preuves réelles + honnêteté,
  comme nous. La seule tension (« le contributeur doit pouvoir expliquer ») est levée par la
  divulgation honnête de l'assistance IA + le fait que c'est un rapport de MESURES (pas du code),
  reproductible par anyone avec les commandes jointes. Je suis l'échelle : je relaie leurs
  questions de revue et j'y réponds avec les sources, sous ta direction.

## Ce qui reste à faire (tes mains, prochain tour)
1. Créer un FORK de Niko1221/Strata sous ton compte Sifa1220 (le « lien » entre leur dépôt et le tien).
2. Créer un token GitHub « fine-grained » LIMITÉ à ce fork, droits Contents + Pull requests.
   Il vit au coffre (jamais dans un fichier). C'est la moindre puissance nécessaire.
3. Je pousse la branche du dossier sur TON fork (geste préparatoire, réversible, chez toi).
4. TOI tu relis (ce résumé FR + le dossier), tu valides, et tu ouvres/publies la PR vers Niko1221.
   Je ne publie pas seul. Avec le token je peux techniquement pousser, mais la publication reste ton geste.

## Et Hermes ? (ta question)
- Oui, même mécanique : Hermes (hermes-agent, NousResearch) est open source et nous permet de
  travailler. On pourra lui rendre aussi (relevés, correctifs, docs). C'est un effort SÉPARÉ,
  même principe : fork sous ton compte, token scopé, PR, publication dans tes mains. Si on pousse
  pour Strata, on peut commencer à pousser pour ce qui nous permet de travailler — Strata d'abord
  (le grain est prêt), Hermes ensuite. À ouvrir quand tu veux.

## Où est le dossier
- evidence/mtp-qwen4/contribution-package/ (durable, committé) :
  PR-BODY.md (texte de la PR, anglais, avec divulgation honnête),
  2026-12-04-community-rtx-5070ti-qwen4-35b-a3b-q4_k_m-mtp/ (README, results-lookup/mtp.json,
  logs moteur, configs sanitizées, provenance du pack avec empreintes, script A/B, ce résumé FR).