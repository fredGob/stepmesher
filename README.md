# stepmesher — mailleur local STEP → Abaqus

Outil Python 100 % local (gmsh + numpy + scipy, aucune API cloud) qui maille des pièces STEP
individuelles pour Abaqus, avec contrôle qualité automatique et export `.inp`. Le choix de
l'élément dépend de la pièce : **SC8R, un élément dans l'épaisseur**, pour les pièces minces
(tôles pliées, cas majoritaire), tétraèdres pour le reste. Les pièces qui ne relèvent pas du
modèle « deux peaux » (pièces massives, nervures, jonctions en T) basculent sur un
**repli tétraédrique C3D10** (C3D4 en option).

> **État** : les 5 pièces réelles de `stps_test/` sortent avec un maillage valide
> (voir § 9). Tôle constante : `OK`. Épaisseur variable : `OK_APPROX`. Repli tétra : `OK_TET`.
> Pas encore faits : mémoire de recettes SQLite, zones d'épaisseur alignées
> sur le maillage (voir § 10).

---

## 1. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # gmsh, numpy, scipy
pip install pytest          # pour les tests
```

Sous Linux, le module `gmsh` de pip a besoin de quelques bibliothèques système
(sinon `OSError: libGLU.so.1` / `libXft.so.2` à l'import) :

```bash
sudo apt-get install libglu1-mesa libxft2 libxinerama1 libxcursor1 libfontconfig1 libxrender1
```

Kernel OpenCASCADE (module OCP : nettoyage du STEP, projection des arêtes choisies, topologie
virtuelle) **et VTK** (interface `stepmesher pick`, fourni par `cadquery_vtk`) :

```bash
pip install -e .[clean]     # cadquery-ocp 7.8.x (la 8.0 casse l'absorption des faces-lanières)
```

`stepmesher pick` s'ouvre dans le navigateur (serveur local Flask, installé avec stepmesher ; avec
`pip install -e . --no-deps` : `pip install flask`). La bibliothèque d'affichage vtk.js (2,5 Mo,
licence BSD) est **livrée avec stepmesher** (`src/stepmesher/web/vendor/`) : aucun accès réseau. Si
elle manquait, le navigateur la chargerait depuis cdn.jsdelivr.net (il passe le proxy du poste,
Python non) ; `STEPMESHER_VTKJS` = chemin d'une autre copie.

## 2. Utilisation

```bash
# mailler un fichier, plusieurs fichiers ou un dossier (récursif avec -r)
stepmesher mesh piece.stp -o out/
stepmesher mesh stps_test/ -o out/ -r

# choisir à la souris la face source, les arêtes à garder / supprimer et les faces régulières, mailler (§ 2.1)
stepmesher pick piece.stp            # navigateur ; écrit piece.keep.json, lu ensuite par `mesh`

# imposer le type d'éléments (défaut auto : règles de famille)
stepmesher mesh piece.stp -o out/ --elements sc8r

# analyse seule : épaisseurs, paliers, peaux, plis, trous, temps
stepmesher inspect piece.stp

# contrôler un .inp
stepmesher validate out/piece.inp

# pièces synthétiques de test
stepmesher gen-testdata synth/

# configuration par défaut (à copier puis passer avec --config)
stepmesher dump-config > ma_config.toml

# assembler les .inp valides d'une campagne dans un modele Abaqus maitre avec includes
python tools/assemble_inp.py result_echelle -o result_echelle/master_include.inp
# meme assemblage, mais avec tous les blocs *PART ecrits dans un seul fichier
python tools/assemble_inp.py result_echelle -o result_echelle/master_flat.inp --flatten

# non-regression : comparer une nouvelle campagne a la reference (§ 7)
python tools/compare_runs.py result_v7 result_v8
```

Options utiles de `mesh` :

| Option | Effet |
|---|---|
| `--config fichier.toml` | surcharge des paramètres (seules les clés présentes changent) |
| `--reference-skin inner\|outer` | peau maillée (défaut : intérieure) |
| `--no-fill-holes` / `--fill-holes MM` | désactive le bouchage / fixe le diamètre seuil |
| `--allow-wedge PCT` | tolère PCT % de triangles, exportés en SC6R |
| `--strategies conform,subdiv` | ordre des stratégies de maillage quad |
| `--tet-order 1\|2` | repli tétra en C3D4 ou C3D10 (défaut 2) |
| `--no-tet` | pas de repli tétra (échec SC8R = `FAILED_QUALITY`) |
| `--threads N` | threads gmsh |
| `--keep-work` | conserve les essais intermédiaires (`out/.work/`) |

Dans `[mesh]`, `max_bend_angle_deg` contrôle le raffinement angulaire des plis structurés.
La valeur par défaut `15.0` conserve le comportement historique ; `30.0` produit des
congés plus grossiers, sous réserve des contraintes de nombre pair et de qualité.

Le script `tools/assemble_inp.py` genere un `*INCLUDE` et une instance `*INSTANCE`
pour chaque `.inp`, ou les blocs `*PART` directement dans le master avec `--flatten`.
Les fichiers `.FAILED.inp` sont exclus par defaut ; ajouter `--include-failed` pour
les inclure. Les noms `*PART` dupliques sont copies dans `<master>_includes/` avec
un nom unique en mode include, sans modifier les fichiers sources.

Code retour : 0 si toutes les pièces sont `OK`, `OK_APPROX` ou `OK_TET`, 1 sinon.

### 2.1 Arêtes et faces imposées par l'utilisateur (`stepmesher pick`)

Pour une pièce composite à lâchers de plis, le maillage automatique ne sait pas quelles lignes
comptent, ni quelles faces doivent être en rangées régulières. `stepmesher pick piece.stp` ouvre
l'application dans le navigateur (`http://127.0.0.1:8770/`, serveur local : rien ne sort de la
machine ; Ctrl+C dans la console pour l'arrêter). Même présentation que les applications de
fe_solver : déroulé d'étapes en haut, panneau à gauche, vue 3D à droite. `stepmesher pick` **seul**
ouvre l'application sans pièce : bouton « Choisir un fichier STEP » (fenêtre de choix du poste) ou
chemin collé.

| Étape | Effet |
|---|---|
| **Pièce** | fichier, dossier, nombre de faces / arêtes ; ouvrir une autre pièce |
| **Face source** | un clic sur une face (sarcelle) : **tout le côté qui la porte** devient la face source — maillée en quads puis balayée selon la normale jusqu'à l'autre peau (1 SC8R dans l'épaisseur, nœuds 1-4 sur la source) ; **Automatique** = choix du mailleur (épaisseur variable : peau la moins découpée ; sinon peau intérieure) |
| **Arêtes** | mode **À garder** (vert) / **À supprimer** (rouge), **Ligne entière** (arêtes tangentes prolongées, virage < 20° ; ou Maj+clic), **Annuler** (Ctrl+Z), **Tout effacer** ; touches `G` / `X` |
| **Faces régulières** | un clic ajoute / retire une face (bleu) : maillée en **rangées régulières**, 4 coins trouvés automatiquement (plus forts angles du contour) |
| **Maillage** | éléments **SC8R** (défaut) / **Auto** / **Tétra C3D10**, **Mailler** / **Arrêter**, journal en direct ; sortie dans `piece_maillage/` à côté du STEP |
| **Résultat** | statut, éléments, jacobien min, % hors cibles, faces régulières obtenues / demandées (et raison de chaque refus), fichiers, **Ouvrir le dossier** ; bascule **Géométrie** / **Maillage** (éléments hors cibles en rouge) |

Vue : Iso / Dessus / Dessous (dessus = normale de la pièce ; dessous = face moule) / Recentrer /
Transparence ; glisser = tourner, molette = zoom, Maj+glisser = déplacer. La sélection est
enregistrée à chaque changement (« sélection enregistrée » sous le nom). `--simple` ouvre
l'ancienne fenêtre VTK pilotée au clavier : `g` / `x` (garder / supprimer), Ctrl+Z / Ctrl+S,
`t` / `r` / `h` (transparence / recadrer / aide), `q` (quitter).

La sélection est écrite à côté du STEP (`piece.keep.json`, arêtes et faces décrites par leurs
points : indépendant de la numérotation) ; `stepmesher mesh piece.stp` la lit **automatiquement**.
Une sélection vaut demande de SC8R : une pièce d'une famille maillée en tétra direct (non plane)
est alors maillée en SC8R. Sans sélection, si le tétra direct échoue sur une pièce à deux peaux,
le SC8R est tenté ensuite (le maillage tétra raté est gardé sous `piece.tet.FAILED.inp`).

- **face source** : le côté (peau) qui porte la face cliquée devient la peau de référence, au
  lieu du choix automatique ; la face d'un chant est refusée (journal). Le rapport le dit
  (`analysis.reference_reason` : « peau choisie par l'utilisateur (face source) »), la page de
  résultat aussi (« Côté source ») ;
- **face régulière** : retrouvée par ses points (une face de la peau opposée est reportée sur la
  peau de référence en vis-à-vis) ; ses 4 coins sont les plus forts virages du contour, ses
  côtés opposés reçoivent le même nombre de segments (pair), en accord avec les faces voisines en
  rangées. Refus motivé dans le journal et la page de résultat sinon (pas 4 coins nets, nombres
  de segments incompatibles avec les voisines, face libérée par la recette) : la face est alors
  maillée en libre ;

- **arête à garder** (ligne de lâcher sur la peau de dessus) : projetée selon la normale sur la
  peau d'en face (face moule) et imprimée dans le STEP (découpe OCP, solide contrôlé : validité,
  aires inchangées) ; le maillage porte alors une rangée de nœuds sur la ligne, des deux côtés.
  Les lignes gardées ne sont jamais fusionnées par la topologie virtuelle ni déplacées par la
  relaxation du contour. Une **bande fermée entre deux lignes arrondies** (rampe ou palier entre
  deux boucles de lâcher) est coupée en deux, de part en part, pour être maillée en **rangées
  régulières** (`[edges] band_cuts`) ; une bande à coins vifs (cadre) ou de largeur trop
  variable reste en maillage libre (déjà en rangées pour un cadre) ;
- **arête à supprimer** : retirée du seul modèle de maillage de la peau de référence — arête du
  contour : son sommet n'impose plus de nœud (sauf vrai coin > 30°) ; arête intérieure entre
  deux faces tangentes de même surface (écart < 0,05 mm) : les deux faces sont réunies. Refus
  motivé dans le journal sinon (faces non tangentes, ligne sélectionnée en partie).

Le rapport JSON (`edges`) et le journal donnent le détail (lignes retrouvées, imprimées,
supprimées, faces régulières, face source). Options : `--out` (autre fichier), `--size` (finesse
d'affichage), `--port` (défaut 8770, ou le suivant libre), `--no-browser`, `--screenshot img.png`
(image sans fenêtre), `--simple` (fenêtre VTK au clavier), `--config` (configuration passée au
maillage lancé par le bouton). `[edges] enabled = false` ignore les sélections.

## 3. Sorties (par pièce, dans `-o`)

| Fichier | Contenu |
|---|---|
| `<pièce>.inp` | maillage Abaqus (voir § 6) |
| `<pièce>.vtu` | même maillage pour ParaView : épaisseur, jacobien, zone, face CAD, normales, axe 1, éléments hors cible |
| `<pièce>_orientation.csv` | SC8R : par élément, normale, direction d'empilement, axe local 1, épaisseur, zone |
| `<pièce>.json` | rapport complet : analyse, nettoyage, recette, métriques, **tous les essais et la raison de chaque échec**, durées |
| `<pièce>.log` | journal lisible |
| `summary.csv` | synthèse du lot, une ligne par pièce (statut, type d'élément, nb d'éléments, qualité, temps) |

Si aucun essai ne passe les critères, le meilleur essai est tout de même exporté sous
`<pièce>.FAILED.inp` (statut `FAILED_QUALITY`) pour diagnostic.

Statuts : `OK` (SC8R, tôle constante), `OK_APPROX` (SC8R, épaisseur variable, transitions d'épaisseur lissées),
`OK_TET` (repli C3D10/C3D4), `FAILED_QUALITY`, `FAILED`, `ANALYSIS_FAILED`, `INVALID_INP`.

## 4. Principe

### 4.1 Nettoyage du STEP et tri des surfaces

1. **Import non destructif.** Correction des faces dégénérées. Tout nettoyage est rejeté
   (géométrie brute conservée) si le nombre de solides change ou si le volume varie de plus
   de `healing.max_volume_change` (1e-3 relatif).
2. **Micro-arêtes** (bouts d'arêtes CATIA de quelques centièmes de mm). Deux traitements :
   - *passe A (géométrie brute)* : les micro-arêtes restent dans la CAD, mais les nœuds du
     maillage qui s'y trouvent sont **glissés** le long de l'arête voisine colinéaire, et un
     élément dont le bord est plus court que `micro_edge_ratio × min_size_mm` est considéré
     comme **imposé par la CAD** (exclu des critères cibles, jamais des critères durs) ;
   - *passe B (géométrie corrigée)*, seulement si la passe A échoue : les micro-arêtes sont
     supprimées à l'import (`Geometry.OCCFixSmallEdges`, tolérances `healing.small_edge_tol_mm`),
     avec le même contrôle de volume.
   Supprimer systématiquement les micro-arêtes à l'import casse certaines faces BSpline
   (face non maillable, surfaces auto-intersectantes pour le tétra) : c'est pourquoi la
   géométrie brute est essayée d'abord.
   - *nettoyage OCP* (`healing.occ_wireframe`, kernel OpenCASCADE) : effondre les micro-arêtes
     en préservant le solide. Import **tolérant aux versions** d'OCP. Comme ce nettoyage peut
     **sur-nettoyer** certaines pièces (arêtes utiles effondrées → hexa écrasés), quand il a
     réellement modifié la géométrie le SC8R est tenté **sur la géométrie nettoyée ET sur la
     brute** et le **meilleur résultat** est retenu (pas de double coût sinon).

Après l'analyse, un **avis de faisabilité SC8R** (`analyze/feasibility`) donne un score 0..1
et un verdict (sc8r / hard / tet), calculés sur les caractéristiques (couverture de peau,
équilibre des deux peaux, faces en échec), journalisés et repris dans `summary.csv` / le JSON —
utile pour trier une campagne. Déviation directe vers le tétra seulement si
`mesh.skip_sc8r_below > 0` (désactivée par défaut, seuils à calibrer sur une vraie campagne).
3. **Tri des surfaces utiles.** Rayons lancés vers l'intérieur de la matière depuis une
   triangulation grossière (KDTree par classes de taille + Möller-Trumbore vectorisé, aucune
   requête OCC point par point) : épaisseur locale et face opposée de chaque face. Chaque face
   est classée **peau** (a une face opposée à distance plausible) ou **chant** (flanc
   d'épaisseur, bord biseauté), puis propagation aux faces tangentes d'épaisseur cohérente
   (plis, lanières CATIA) et répartition des peaux en deux côtés par 2-coloration.
   Seule la peau de référence est maillée ; l'autre peau sert de cible au décalage ; les chants
   ne sont jamais maillés.
4. **Plaque ou pas plaque.** Classement *tôle constante* / *épaisseur variable* (paliers
   détectés par histogramme pondéré) / *massive* (pas de peaux appariées, ou volume
   incompatible avec aire × épaisseur). Une pièce massive part directement en tétra.
5. **Trous** : les trous débouchants sous le seuil (`holes.max_diameter_mm`,
   `max_diameter_frac` × diagonale) sont bouchés et listés dans le JSON (centre, axe,
   diamètre, méthode). Voie rapide : reconstruction des faces sans leurs boucles puis
   recouture ; repli : *defeaturing* OCC.

### 4.2 Maillage SC8R

6. **Peau de référence** : l'intérieure (aire minimale) pour une tôle, afin que le décalage
   diverge aux plis ; la moins fragmentée (non usinée) pour une pièce à épaisseur variable.
7. **Maillage quad** de la peau de référence (Frontal-Delaunay quads + blossom full-quad),
   taille `clamp(min(size_frac × diagonale, k × épaisseur), min, max)`, raffinée aux plis,
   trous conservés et arêtes courtes. Plis à 4 côtés (ou à côtés chaînés) en **maillage
   transfini** : même nombre d'éléments sur les génératrices de plis voisins, pour que les
   bandes entre plis restent régulières.
8. **Réparation locale** : bascule d'arête + lissage autour des quads de qualité < 0,2,
   acceptée seulement si le pire quad s'améliore sans dégrader ses voisins.
9. **Décalage** de chaque nœud selon la normale CAD exacte (bissectrice et onglet
   `1/cos(θ/2)` aux angles vifs), rayon jusqu'à la peau opposée ou aux chants de sortie, puis
   **projection exacte** sur la surface CAD. Nœuds sans cible : déplacement moyen de leurs
   voisins, puis projection. Un démêlage local (lissage des déplacements) corrige les éléments
   retournés aux raccords.
10. **Contrôle qualité**, puis export.

### 4.3 Recettes adaptatives

Le premier essai utilise la recette par défaut. Si un essai échoue, les faces CAD qui portent
les éléments fautifs sont identifiées et **un seul levier** est appliqué à la meilleure
recette obtenue jusque-là (recherche gloutonne), dans cet ordre :

| Levier | Effet |
|---|---|
| `alg` | change l'algorithme 2D des faces fautives (6 → 1 → 5) |
| `free` | libère les plis transfinis impliqués (maillage libre) |
| `merge` | fusionne localement les faces fautives en surface composite |

Puis les variantes de taille (`size_variants`) et la stratégie `subdiv` (100 % quads garanti,
qualité moindre). Libellés dans le rapport : `conform+5 faces remaillées×1`,
`conform-libre×0.7`, etc.

Ordre complet pour une pièce : passe A (brute) → passe B (micro-arêtes corrigées, si la
passe A échoue et que la correction a été acceptée à l'import) → repli tétra.
Chaque essai tourne dans un **sous-processus isolé avec délai** : un plantage ou un blocage
de gmsh devient un simple essai échoué.

### 4.4 Repli tétraédrique

Déclenché pour une pièce massive, ou quand toutes les recettes SC8R ont échoué. Sources
géométriques essayées dans l'ordre : géométrie préparée, STEP avec correction de micro-arêtes
0,01 puis 0,005 mm, STEP brut ; trois combinaisons d'algorithmes gmsh par source. Chaque
combinaison est isolée (gmsh peut planter sur une surface auto-intersectante).

- C3D10 : nœuds milieux sur la CAD si tous les éléments courbes restent valides, sinon sur
  les arêtes droites (signalé dans le JSON) ; numérotation Abaqus vérifiée par géométrie.
- Critères : aucun volume négatif, qualité de forme (rayon inscrit normalisé) ≥
  `tet.min_shape_quality` hors éléments imposés par une micro-géométrie CAD (arête < 10 % de
  la taille mini), écart de volume maillage / CAD reporté.

## 5. Critères de qualité SC8R (`[quality]`)

- **Critères durs**, vérifiés sur 100 % des éléments : aucun élément retourné, jacobien
  normalisé ≥ `hard_min_scaled_jacobian` (0,1), 100 % quads (sauf `allow_wedge_pct`), erreur de
  reprojection ≤ 5 % de l'épaisseur, et pour une tôle constante écart d'épaisseur ≤ 15 %.
- **Critères cibles** : jacobien ≥ 0,2, élancement ≤ 10, angles entre 20° et 160°,
  gauchissement ≤ 20°. Au plus `soft_violation_pct` des éléments peuvent être hors
  cible : **0,2 %** pour une tôle constante, **1,0 %** (`soft_violation_pct_variable`) pour une
  pièce à épaisseur variable (les rampes imposent quelques hexa en biais à la transition lissée).
  Ils sont regroupés dans `ES_QUALITY_WARN` et listés dans le JSON.
  `soft_violation_pct = 0` rend tous les critères stricts.

Pourquoi deux niveaux : sur des pièces CATIA réelles, quelques quads à angle presque plat se
forment au contact des arcs de bord courts (dégagements de pli) ; l'angle y est imposé par la
géométrie.

## 6. Contenu du `.inp`

SC8R :
- `*NODE`, `*ELEMENT, TYPE=SC8R` (et `SC6R` si `--allow-wedge`) ;
- node sets : `NS_SKIN_REF`, `NS_SKIN_OPP`, `NS_FREE_EDGES`, `NS_HOLE_EDGES` ;
- element sets : `ES_ALL`, `ES_BENDS`, `ES_FLAT`, `ES_ZONE_<i>` (une zone par palier
  d'épaisseur), `ES_QUALITY_WARN` ;
- surfaces des **deux peaux externes** (toutes deux complètes, chants exclus) :
  `SURF_INNER` / `SURF_OUTER` (peau intérieure = côté concave des plis, d'aire la plus
  faible ; si l'écart d'aire est < 0,5 %, pièce quasi plane : le `.inp` et le JSON
  signalent que la distinction intérieure/extérieure est peu significative), et les mêmes peaux sous
  les noms `SURF_REF` (faces S1, nœuds 1-4) / `SURF_OPP` (faces S2, nœuds 5-8). Le JSON
  indique quelle face (S1/S2) porte chaque surface et les aires ;
- une seule `*SHELL SECTION` sur `ES_ALL` : `MATERIAL=TBD`, `STACK DIRECTION=3`,
  épaisseur constante = moyenne des épaisseurs d'éléments du maillage. L'orientation par
  élément (blocs `*DISTRIBUTION` / `*ORIENTATION`) est retirée pour l'instant — invalide
  telle quelle dans `*PART` ; les axes 1/2 par élément restent disponibles dans
  `_orientation.csv` pour la réintroduire plus tard.

Tétra : `*ELEMENT, TYPE=C3D10` (ou C3D4), `NS_SKIN`, `ES_ALL`, `ES_QUALITY_WARN`,
`*SOLID SECTION, MATERIAL=TBD`.

**Aucun bloc matériau** : définir `*MATERIAL, NAME=TBD` (ou renommer) avant calcul.
Fichiers en ASCII pur (pas d'accents) pour Abaqus.

## 7. Non-régression entre campagnes

```bash
python tools/compare_runs.py result_v7 result_v8 [--tol-el 0.10]
```

Compare les `.json` pièce par pièce (statut, type d'élément, nombre d'éléments, jacobien
min, % hors cibles). Régression = statut moins bon (`OK`/`OK_APPROX` > `OK_TET` >
`FAILED_QUALITY` > reste), jacobien min en baisse de plus de 0,02 ou hors cibles en hausse de
plus de 0,1 point à statut égal. Écart de nombre d'éléments > 10 % signalé. Code retour 1
si au moins une régression. À lancer après toute modification du mailleur.

## 8. Configuration

`stepmesher dump-config` affiche tous les paramètres commentés. Les principaux :

| Clé | Défaut | Rôle |
|---|---|---|
| `mesh.nominal_size_mm` | 10 | taille cible = nominal × min(1, (diag / `nominal_ref_diag_mm`)^`nominal_size_exponent`)… |
| `mesh.nominal_ref_diag_mm` / `nominal_size_exponent` | 600 / 0,15 | … soit 7,9 mm à 130 mm, 10 mm au-delà de 600 mm (0 = règle `size_frac`)… |
| `mesh.thickness_factor` | 10 | … plafonnée à k × épaisseur locale… |
| `mesh.min_size_mm` / `max_size_mm` | 0,5 / 50 | … et bornée |
| `mesh.n_per_bend` / `n_per_hole` | 4 / 12 | raffinement des plis / trous conservés |
| `mesh.micro_edge_ratio` | 0,2 | bord < ratio × taille mini = imposé par la CAD |
| `mesh.adaptive_attempts` | 8 | essais adaptatifs supplémentaires par passe |
| `holes.max_diameter_mm` / `max_diameter_frac` | 12 / 0,02 | seuil de bouchage = min des deux |
| `healing.small_edge_tol_mm` | [0.02, 0.01] | tolérances de la passe B |
| `quality.soft_violation_pct` / `_variable` | 0,2 / 1,0 | % d'éléments tolérés hors cible (constante / variable) |
| `quality.soft_violation_min_count` | 5 | nombre d'éléments hors cible toujours toléré (petits maillages) |
| `tet.order` | 2 | 2 = C3D10, 1 = C3D4 |
| `general.attempt_timeout_s` / `part_time_budget_s` | 600 / 2400 | délais |
| `edges.enabled` / `imprint` | true / true | lecture de `piece.keep.json` / projection des arêtes gardées |
| `edges.match_tol_mm` / `coincident_tol_mm` | 0,05 / 0,3 | correspondance des arêtes / ligne déjà présente en face |

## 9. Tests et résultats

```bash
pytest -m "not real"     # pièces synthétiques
pytest -m real           # pièces réelles de stps_test/ (lent)
```

Couverture : épaisseurs à ±1 %, nature, plis (rayon et angle exacts), trous bouchés et
conservés, arêtes vives, choix de la peau de référence, paliers d'épaisseur, 100 % quads,
1 élément dans l'épaisseur, jacobien, onglet au coin trièdre, reprojection < 1 %, bloc massif
→ C3D10 (ordre des nœuds milieux), validateur `.inp`, aller-retour `.inp`, ASCII pur,
orthonormalité des repères, invariance du hash par déplacement rigide, confinement des
plantages et délais, garde-fou de performance.

État : tests synthétiques (`pytest -m "not real"`) + 7 sur pièces réelles (~20 min).
Conseiller LLM retiré (sept. 2026) : recherche de recette déterministe seule.

### Pièces réelles `stps_test/` (conteneur 2 cœurs / 7 Go)

| Pièce | Nature détectée | Statut | Éléments | Qualité min / 5e centile | Hors cible | Essais | Temps |
|---|---|---|---|---|---|---|---|
| part_000 | tôle constante 4,34 mm, 3 plis | **OK** | 4 513 SC8R | SJ 0,163 / 0,82 | 0,09 % | 1 | 7 s |
| part_093 | usinée 3 / 4,3 / 6 / 8,3 mm, jonction en T | **OK_TET** | 209 834 C3D10 | forme 0,002* / 0,49 | – | 24 | 346 s |
| part_145 | variable, 6 paliers 3,4 → 10 mm | **OK_APPROX** | 17 344 SC8R | SJ 0,158 / 0,71 | 0,18 % | 3 | 182 s |
| part_201 | variable 3,2 / 5,9 / 8,3 mm | **OK_APPROX** | 12 814 SC8R | SJ 0,418 / 0,87 | 0 % | 1 | 104 s |
| part_349 | variable 1,14 / 1,24 / 1,99 mm, 4 plis | **OK_APPROX** | 67 320 SC8R | SJ 0,106 / 0,73 | 0,19 % | 2 | 417 s |

SJ = jacobien normalisé. Tous les `.inp` passent le validateur interne. Toutes les pièces
passent en géométrie brute (passe A).
\* part_093 : 33 tétras de forme < 0,05 exemptés car imposés par des micro-arêtes CAD
(arête < 10 % de la taille mini) ; écart de volume maillage / CAD 0,5 %. Les 24 essais SC8R
(passes A et B) échouent sur des éléments retournés à la jonction en T avant le repli.

## 10. Limites connues

- **Épaisseur variable** : maillage approché (`OK_APPROX`). Chaque nœud est décalé jusqu'à la
  peau opposée locale, mais les marches d'épaisseur ne sont pas alignées sur le maillage : les
  éléments à cheval forment une rampe (comptés dans `n_step_elements`). Une `*SHELL SECTION`
  par palier.
- **part_093** (jonction en T / nervures) part en tétra : une peau décalée ne peut pas la
  représenter en SC8R.
- **Mémoire de recettes** : l'empreinte (hash exact invariant + vecteur de caractéristiques)
  est calculée et stockée dans le JSON ; la base SQLite et la réutilisation ne sont pas encore
  branchées (statut mémoire toujours `NEW`).
- **Temps** : les grosses pièces à épaisseur variable demandent plusieurs essais
  (3 à 5 min par essai sur part_349 avec 2 cœurs).
- **Déterminisme** : avec `threads > 1`, gmsh peut produire quelques éléments de plus ou de
  moins d'une exécution à l'autre. `threads = 1` pour un résultat reproductible.
- **Stratégie `compound`** (surfaces composites globales) : disponible mais retirée des défauts
  (plantages et délais sur les pièces CATIA testées) ; la fusion locale reste un levier adaptatif.
- **À confirmer au premier datacheck Abaqus** :
  1. pour les continuum shells, l'épaisseur mécanique vient de la géométrie nodale ; la valeur
     écrite dans `*SHELL SECTION` est une épaisseur nominale constante (moyenne du maillage) ;
  2. `STACK DIRECTION=3` avec la numérotation 1-4 / 5-8 produite ;
  3. C3D10 : ordre des nœuds milieux (vérifié par géométrie, à confirmer par Abaqus).
  - Orientation par élément (`*DISTRIBUTION` / `*ORIENTATION`) retirée pour l'instant :
    invalide telle quelle dans `*PART`, à réintroduire plus tard depuis `_orientation.csv`.
