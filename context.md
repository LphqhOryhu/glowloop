# Contexte du projet Glowloop

À lire en premier. Ce fichier s'adresse à un Claude qui découvre le projet. État au 29 décembre 2026, vers 11 h (heure de Paris).

## Objectif

Faire le maximum de vues sur TikTok avec le compte **@glowloop**, grâce à des vidéos verticales « satisfaisantes » générées en Python.

- Le public est international : tout le texte à l'écran et les légendes sont en **anglais**.
- Hugo, à qui appartient le projet, parle français : lui répondre en français, et ne jamais utiliser le tiret cadratin.
- L'identité (couleurs, police, ton, bios) est dans `brand-kit/kit_identite.md`. En bref : fond presque noir, éléments néon avec halo, titres blancs à contour noir en Inter ExtraBold.

## Premier travail prévu

Faire une **version 2 de `double-drop/double_drop.py` dans un nouveau fichier** (par exemple `double-drop/double_drop_v2.py`), sans modifier l'original. Hugo veut comparer les deux.

- 30 à 40 s, avec un rythme lisible
- grosse casse dès la première seconde, sans introduction
- rendu plus beau : lumière, particules, impacts, sons synchronisés
- textes lisibles sur téléphone, hors des zones couvertes par les boutons TikTok
- une fin qui reboucle sur le début
- générer la vidéo, extraire des images, les regarder et corriger ce qui est moche avant de la montrer
- dire à Hugo ce qui a changé et pourquoi

Faire cette seule vidéo d'abord, pas toutes les autres. L'original à battre est `double-drop/barriers_x2.mp4` (62,9 s).

## Résultats des vidéos publiées

Chiffres relevés le 29/12 vers 10 h 45. Les volumes sont petits : ce sont des indices, pas des preuves.

| Vidéo | Publiée (Paris) | Durée | Vues | Visionnage moyen | Rétention |
|---|---|---|---|---|---|
| Fire vs Ice (`ball-duel`) | 28/12, 12 h 31 | 63 s | 6 | inconnu | presque pas distribuée |
| Course de billes (`marble-race`) | 29/12, 0 h 30 | 73 s | 269 | 4,64 s | 1,1 % vue en entier, environ la moitié partis dès la première seconde |
| Barrières x2 (`double-drop`) | 29/12, 10 h 05 | 62 s | 100 en 40 min | 6,5 s | environ 40 % partis dès la première seconde |

## Leçons à appliquer

1. Une action spectaculaire dès la **première image**. Pas d'introduction ni de présentation. La vidéo des barrières commence par une seule barrière cassée, ce qui est trop faible.
2. Viser **30 à 40 s**. Hugo a trouvé la version de 25 s de la course trop rapide.
3. Ne pas révéler le gagnant dans la légende ni dans les hashtags.
4. Soigner les visages : Hugo a trouvé la première tête d'humain de `bite-force` ratée.
5. Mettre 3 à 5 hashtags de la niche. Base : `#satisfying #oddlysatisfying #physics #asmr`, plus un spécifique.

## Programme de publication

Trois vidéos par jour, à **10 h, 14 h et 21 h**, heure de Paris.

| Date | Vidéo | Fichier |
|---|---|---|
| 29/12, 14 h | Mâchoires | `bite-force/bite_force.mp4` |
| 29/12, 21 h | Course des pays, 40 s | `marble-race/marble_race_countries_40s.mp4` |
| 30/12 | Zodiaque, 40 s | `marble-race/marble_race_zodiac_40s.mp4` |
| 30/12 | Volt vs Swarm, court | `ball-duel/volt_vs_swarm_short.mp4` |
| 30/12 | Fusion 2048, courte | `merge-drop/merge_2048_short.mp4` |

Toutes les vidéos ne sont pas forcément dans ce dossier : `barriers_x2.mp4` est fournie pour la comparaison, les autres sont dans les fichiers du projet Claude de Hugo.

## Installation sous Windows

Il faut Python et ffmpeg. Dans PowerShell, depuis ce dossier :

```powershell
winget install Gyan.FFmpeg      # puis rouvrir le terminal
ffmpeg -version                 # doit répondre
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install pygame-ce numpy pymunk skia-python pillow
```

Si l'installation d'un paquet échoue, vérifier d'abord qu'il existe pour la version de Python installée.

Les scripts ont été écrits et utilisés sous Linux. **Ils n'ont pas été testés sous Windows.** Points repérés en lisant le code :

- **Police** : ils cherchent Inter à un chemin Linux, puis prennent Arial Bold sous Windows. Le rendu sera donc différent des vidéos d'origine. Pour garder l'identité, télécharger Inter (gratuite) et ajouter son chemin en tête de `FONT_CANDIDATES` (ou de `FONTS` dans `bite_force.py`).
- **`brand-kit/make_kit.py`** n'a aucune police de secours : changer `FONT` et `FONT_M` avant de le lancer.
- **`marble_race.py --hue`** : la valeur n'est pas transmise aux processus de calcul comme le sont le thème et la version courte. Les couleurs peuvent donc être fausses sous Windows. À vérifier sur une image.
- Garder le bloc `if __name__ == "__main__":` dans tout nouveau script qui utilise plusieurs processus.

## Les scripts

Tous produisent du 1080x1920 à 60 images/s, avec des sons entièrement synthétisés. À durée donnée, la même graine (`--seed`) refait la même vidéo. Sauf pour `double_drop.py` et `bite_force.py`, le script simule beaucoup de parties et garde la meilleure si aucune graine n'est donnée.

Exemple de lancement, à adapter à chaque script :

```powershell
cd double-drop
..\.venv\Scripts\python.exe double_drop.py --preview --out test.mp4
```

Dans la suite, `python` désigne `..\.venv\Scripts\python.exe`. Toujours donner un nouveau nom à `--out` : ffmpeg est lancé avec `-y` et **écrase le fichier existant sans prévenir**.

### `double-drop/double_drop.py`

Une balle casse deux fois plus de barrières à chaque rebond : 1, 2, 4, jusqu'à 2048.

- `--bounces` (2 à 14, 12 par défaut), `--speed`, `--seed` (trajectoire, couleurs, musique), `--title`, `--out`, `--preview`
- `--stills 3,20,50` : images de contrôle en JPG, sans vidéo
- `python double_drop.py --bounces 10 --out court.mp4` : de 1 à 512, environ 38 s d'après les réglages du script

Dans le code : `Timeline` calcule tout le mouvement, `PLOW_T` et `SPACING` règlent la durée et l'écart des barrières à chaque chute, `build_audio` fait le son, `BarField` et `render` font l'image.

### `marble-race/marble_race.py`

Course de billes à élimination, avec de la vraie physique (pymunk). Musique : Grieg, domaine public.

- `--theme classic|countries|zodiac`
- `--calm` : version de 35 à 50 s, sans présentation. C'est le bon format aujourd'hui.
- `--short` : version de 23 à 35 s, jugée trop rapide
- `--order` : sections parmi `pegs,ramps,bumpers,spinners,holes` (5, ou 4 avec `--calm`, ou 3 avec `--short`)
- `--exclude HONEY,ICE` (gagnantes à éviter), `--hue`, `--seed`, `--start`, `--tries`, `--min`, `--max`, `--title`, `--out`, `--preview`
- `--still 1 10 20` : images de contrôle
- `python marble_race.py --calm --theme countries --start 1000 --out pays_2.mp4`

### `ball-duel/ball_duel.py`

Duel entre deux balles de 100 PV dont la compétence se renforce : `FIRE`, `ICE`, `VOLT`, `VENOM`, `SWARM`, `VAMP`.

- `--short` : 36 à 43 s, avec un gros choc dès la première seconde. Sans cette option : 61,5 à 80 s.
- `--balance` : tableau des taux de victoire
- `--seed`, `--start`, `--tries`, `--min`, `--max`, `--title`, `--out`, `--preview`, `--stills 1 10 20`
- `python ball_duel.py VOLT VAMP --short --out volt_vs_vamp_short.mp4`

### `merge-drop/merge_drop.py`

Fusion de balles numérotées, façon 2048. La fin vide la boîte pour reboucler.

- `--short` : 36 à 42 s, commence boîte pleine sur une grosse fusion. Sans cette option : 62 à 85 s.
- `--goal 256|512|1024|2048`, `--seed`, `--start`, `--tries`, `--min`, `--max`, `--title`, `--out`, `--preview`, `--still 1 10 20`
- `python merge_drop.py --short --start 1000 --out fusion_2.mp4`

### `bite-force/bite_force.py` et `bite_art.py`

Des animaux de plus en plus forts mordent des objets de plus en plus résistants. Les dessins et les listes `ANIMALS` et `OBJECTS` sont dans `bite_art.py`. Légende, commentaire à épingler et sources des chiffres : `legende_et_sources.md`.

- version courte par défaut (environ 30 s), `--long` (62 s, 7 animaux)
- `--only LION,CROCODILE,T-REX`, `--speed`, `--title`, `--out`, `--stills 1,20,50`
- pas d'option `--preview`

### `ring-escape/ring_escape.py`

Une balle s'échappe d'anneaux qui tournent, chaque rebond joue une note de « Für Elise ». Premier format du projet, sans version courte dédiée.

- `--rings` (32 par défaut), `--seed`, `--start`, `--min`, `--max`, `--title`, `--out`, `--preview`
- pas d'option d'images de contrôle : extraire les images avec ffmpeg

### `brand-kit/make_kit.py`

Régénère le logo et la bannière : `python make_kit.py dossier_sortie "GLOWLOOP"`. Le dossier de sortie doit déjà exister.

## Méthode de travail conseillée

1. Tester avec des images de contrôle, puis `--preview`, et ne lancer le rendu final qu'à la fin.
2. Extraire des images d'une vidéo : `ffmpeg -i test.mp4 -vf fps=1 images\img_%03d.png` (créer le dossier `images` avant). Regarder surtout la toute première.
3. Vérifier la durée avec `ffprobe`, la lisibilité des textes et le raccord entre la fin et le début.
4. Ne jamais modifier un original : créer un nouveau fichier.
