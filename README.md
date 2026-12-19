# Sylva 🌿

Application web (PWA) qui reconnaît **en temps réel** les plantes, fleurs, arbres et champignons
à travers la caméra de l'iPhone, **sans prendre de photo**. Il suffit de viser : le nom de l'espèce
et une brève description s'affichent en direct.

- **Temps réel** : la zone du viseur est analysée en continu (2 à 5 images/s selon l'appareil). Aucune image n'est enregistrée.
- **Sur l'appareil** : le modèle d'IA tourne dans Safari (GPU via WebGPU sur iOS 26/27, sinon CPU). Après le premier lancement, tout marche **hors connexion**.
- **935 espèces de France** : 124 arbres, 102 arbustes, 379 fleurs, 148 autres plantes (herbes, fougères, mousses, plantes d'intérieur, potager), 174 champignons et 8 lichens.
- **Fiche** : nom français, nom scientifique, famille, niveau de confiance, brève description (Wikipédia), autres possibilités.
- **Sécurité** : badges *Mortel / Toxique / Irritant*, mises en garde sur les confusions dangereuses (ail des ours / muguet / colchique, gentiane / vératre, girolle / clitocybe de l'olivier…) et avertissement systématique sur les champignons.
- **Option précision** : avis de [Pl@ntNet](https://my.plantnet.org/) (clé gratuite, 500 identifications/jour) quand l'image est stable.

> ⚠️ **Sylva peut se tromper.** Ne consommez jamais une plante ou un champignon sur la foi d'une
> application : faites vérifier votre cueillette par un pharmacien ou une association mycologique.
> En cas d'intoxication : 15 ou centre antipoison.

---

## Mise en ligne (GitHub Pages, ~15 min la première fois)

La caméra n'est accessible qu'en HTTPS : GitHub Pages fournit l'hébergement HTTPS gratuitement,
et un workflow GitHub Actions construit le modèle d'IA à votre place (rien à installer sur votre Mac).

1. **Créez un dépôt** sur GitHub (par ex. `sylva`, public pour GitHub Pages gratuit).
2. **Poussez le code** depuis ce dossier :
   ```bash
   cd sylva
   git init -b main
   git add .
   git commit -m "Sylva : reconnaissance des plantes en direct"
   git remote add origin https://github.com/VOTRE-COMPTE/sylva.git
   git push -u origin main
   ```
   (ou, avec la CLI GitHub : `gh repo create sylva --public --source . --push`)
3. Sur GitHub : **Settings → Pages → Build and deployment → Source : « GitHub Actions »**.
4. Onglet **Actions** : le workflow *Construire et publier Sylva* se lance (relancez-le avec
   *Run workflow* s'il a démarré avant l'étape 3). Il :
   - télécharge le modèle [BioCAP](https://huggingface.co/imageomics/biocap) (repli automatique sur BioCLIP),
   - le convertit pour le navigateur (ONNX 8 bits pour le CPU, 16 bits pour le GPU),
   - calcule les empreintes des 935 espèces,
   - récupère les descriptions sur Wikipédia,
   - mesure la précision sur des photos de Wikipédia (résultat dans le journal, étape *Auto-évaluation*),
   - publie le site. Les lancements suivants réutilisent le modèle en cache (1 à 2 min).
5. Ouvrez **https://VOTRE-COMPTE.github.io/sylva/** dans Safari sur l'iPhone, puis
   **Partager → Sur l'écran d'accueil**. Lancez Sylva depuis l'icône, autorisez la caméra, et visez !

### Depuis l'iPhone, sans Mac

L'app GitHub sait créer le dépôt mais pas y envoyer un dossier : il faut aussi un client Git comme
[Working Copy](https://workingcopyapp.com/) (l'envoi « push » y est une fonction payante).

1. Enregistrez `sylva.zip` dans Fichiers (« Sur mon iPhone ») et touchez-le pour le décompresser.
   Manipulez toujours le dossier `sylva` en entier : `.github` et `.gitignore` sont invisibles dans Fichiers mais indispensables.
2. App GitHub : **+ → Create repository**, nom `sylva`, **Public**, sans README, .gitignore ni licence.
3. Fichiers : copiez le dossier `sylva` et collez-le dans l'emplacement **Working Copy** : il devient un dépôt.
4. Working Copy : ouvrez `sylva`, faites le premier **Commit** si des fichiers sont en attente, ajoutez le
   dépôt GitHub dans **Remotes**, puis **Push**.
5. Safari : `https://github.com/VOTRE-COMPTE/sylva/settings/pages` → Source : « GitHub Actions ».
6. Suivez le workflow dans l'app GitHub (onglet Actions), puis installez Sylva depuis Safari comme ci-dessus.

Au premier lancement, l'app télécharge le modèle une seule fois (≈ 173 Mo en mode GPU, ≈ 99 Mo en mode CPU) :
le Wi-Fi est conseillé. Le moteur est choisi automatiquement : GPU en calcul 16 bits si l'iPhone le permet,
sinon GPU en calcul 32 bits, sinon CPU. Vous pouvez le forcer dans les réglages.

## Utilisation

| Geste | Effet |
| --- | --- |
| Viser | L'espèce s'affiche dès que la confiance est suffisante (le viseur passe au vert) |
| Toucher la fiche (ou glisser vers le haut) | Fiche détaillée : description complète, lien Wikipédia, autres possibilités ; l'analyse se met en pause |
| ⏸ / ▶ | Figer / reprendre l'analyse |
| 1× / 2× / 3× | Zoom numérique pour les petites fleurs ou les champignons |
| Toucher une « autre possibilité » | Affiche cette espèce à la place |
| Pastille en haut à gauche / ⚙︎ | Réglages : moteur (Auto, GPU, CPU), clé Pl@ntNet, à propos |

Conseils : cadrez **une seule** plante, de près (fleur, feuille ou champignon entier), avec une bonne lumière.
Pour un champignon, montrez si possible le chapeau **et** le dessous (lames, tubes).

### Avis Pl@ntNet (facultatif)

1. Créez un compte sur [my.plantnet.org](https://my.plantnet.org/) et générez une clé API (gratuit jusqu'à 500 identifications par jour).
2. Dans les réglages de la clé, autorisez le domaine `VOTRE-COMPTE.github.io` (sinon le navigateur bloque l'appel).
3. Dans Sylva : ⚙︎ → *Avis de Pl@ntNet* → collez la clé → *Enregistrer*.

Quand l'image est stable, Sylva envoie la zone visée à Pl@ntNet et indique s'il confirme ou propose
une autre espèce (touchez la proposition pour l'afficher). Plantes uniquement, pas les champignons.

## Personnaliser

- **Liste des espèces** : `data/species.csv` (séparateur `;`, UTF-8, s'ouvre dans Numbers ou Excel).
  Colonnes : `categorie` (arbre, arbuste, fleur, plante, champignon, lichen), `nom_scientifique`,
  `nom_francais`, `nom_anglais` (aide le modèle), `famille` (doit exister dans `data/taxonomy.csv`),
  `toxicite` (vide, irritant, toxique, mortel), `note` (mise en garde affichée).
  Poussez la modification : le workflow recalcule tout automatiquement.
- **Modèle** : variable de dépôt `MODEL_ID` (*Settings → Secrets and variables → Actions → Variables*),
  par défaut `imageomics/biocap`, alternative `imageomics/bioclip`.
- **Seuils de décision** (sensibilité, lissage) : objet `TUNING` en haut de `web/js/recognizer.js`.

## En cas de souci

| Problème | Solution |
| --- | --- |
| Le workflow échoue à « Construire le modèle » | Relancez-le (*Actions → Run workflow*) : Hugging Face peut être momentanément indisponible. Si BioCAP pose problème, définissez la variable `MODEL_ID` = `imageomics/bioclip`. |
| « Get Pages site failed » | Activez *Settings → Pages → Source : GitHub Actions*, puis relancez le workflow. |
| Descriptions manquantes | Relancez le workflow avec l'option *Reconstruire le modèle* (l'étape Wikipédia est refaite). En ligne, l'app les récupère aussi d'elle-même. |
| La caméra ne démarre pas | Autorisez la caméra pour le site dans les réglages de Safari, et ouvrez bien l'adresse `https://`. |
| Analyse lente ou l'app se ferme | ⚙︎ → *Moteur d'analyse* → essayez « CPU » (plus lent mais plus économe en mémoire). |
| Nouvelle version pas visible | Fermez complètement l'app puis relancez-la : la mise à jour s'installe en arrière-plan. |

La précision mesurée par le workflow (étape *Auto-évaluation*) s'affiche aussi dans ⚙︎ → *À propos*.

## Développement local

```bash
npm ci                                                  # ONNX Runtime Web
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r tools/requirements.txt
python tools/build_model.py                             # -> build/model (≈ 5 min)
python tools/fetch_descriptions.py                      # facultatif
python tools/assemble_site.py                           # -> _site
npm run serve                                           # http://localhost:8080
```

`python tools/build_model.py --random-weights --limit 40` produit un modèle de test sans rien télécharger
(les résultats n'ont alors aucun sens, l'app l'indique). Pour tester sur l'iPhone, il faut une adresse HTTPS :
le plus simple est de pousser sur GitHub Pages.

## Fonctionnement

```
caméra ──► zone du viseur (224×224) ──► encodeur d'images BioCAP (ONNX Runtime Web, GPU ou CPU)
                                              │ empreinte 512 dimensions
                                              ▼
       empreintes texte des 935 espèces (+ 13 classes « pas une plante ») ──► similarité ──► probabilités
                                              │ lissage temporel (0,7 s) + hystérésis
                                              ▼
                 fiche : nom, nom scientifique, famille, confiance, toxicité, description Wikipédia
```

BioCAP / BioCLIP sont des modèles « CLIP » entraînés sur TreeOfLife-10M (plus de 450 000 taxons) ;
BioCAP est nettement plus précis sur les champignons (64 % contre 41 % en zéro-shot selon ses auteurs).
Ils reconnaissent une espèce en comparant l'image aux noms taxonomiques
(« Plantae Tracheophyta Magnoliopsida Fagales Fagaceae Quercus robur with common name pedunculate oak »).
Les empreintes texte sont précalculées par le workflow ; seul l'encodeur d'images tourne sur l'iPhone.
Trois variantes de l'encodeur sont publiées : `fp16` (GPU, calcul 16 bits), `w16` (GPU sans support 16 bits :
mêmes poids, calcul 32 bits) et `q8` (CPU, poids quantifiés en 8 bits, calcul 32 bits). L'app ne télécharge que celle qu'elle utilise.

```
sylva/
├── .github/workflows/deploy.yml   construction du modèle + publication GitHub Pages
├── data/species.csv               935 espèces (noms, catégorie, toxicité, mises en garde)
├── data/taxonomy.csv              classification des familles
├── tools/                         scripts Python (modèle, descriptions, évaluation, assemblage)
└── web/                           l'application (HTML, CSS, JS sans dépendance de build)
    ├── js/app.js                  interface et boucle temps réel
    ├── js/engine.js               téléchargement/cache du modèle, ONNX Runtime (WebGPU / WebAssembly)
    ├── js/recognizer.js           scores, lissage, décision
    ├── js/camera.js               caméra et extraction de la zone visée
    ├── js/info.js                 descriptions Wikipédia et avis Pl@ntNet
    └── sw.js                      hors ligne + isolation (WebAssembly multi-cœurs)
```

## Licences et crédits

- Code : MIT (voir `LICENSE`).
- Modèles : [BioCAP](https://huggingface.co/imageomics/biocap) et [BioCLIP](https://huggingface.co/imageomics/bioclip),
  Imageomics Institute, licence MIT (les auteurs demandent que les produits dérivés restent open source).
- Descriptions : [Wikipédia](https://fr.wikipedia.org/), licence CC BY-SA 4.0 (lien vers l'article dans chaque fiche).
- Moteur d'inférence : [ONNX Runtime Web](https://onnxruntime.ai/), MIT.
- Avis facultatif : « The image-based plant species identification service used is based on the Pl@ntNet recognition API,
  regularly updated and accessible through the site https://my.plantnet.org/ ».
