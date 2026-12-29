# image-split : « Devine l'image »

Une image, une réponse, une vidéo. Un carré d'une seule couleur se coupe en 2, puis chaque morceau encore en 2, jusqu'à 16 384 morceaux : l'image devient nette peu à peu. Vidéo 1080x1920, 60 images/s, 30 s, qui reboucle (image et son).

## Installation

```
pip install -r requirements.txt
```

`ffmpeg` n'est nécessaire que pour écrire le mp4. Dans la suite, `python` désigne `..\.venv\Scripts\python.exe` sous Windows.

## Commandes

```
# 1. Juger l'image en quelques secondes : planche à 1, 16, 64, 256, 1024 et 16 384 morceaux
python image_split.py --image photo.jpg --preview

# 2. Ajuster le cadrage si besoin, puis refaire la planche
python image_split.py --image photo.jpg --preview --focus 0.5,0.4 --zoom 1.5

# 3. La vidéo (sur la machine qui a ffmpeg) : photo_split.mp4
python image_split.py --image photo.jpg --answer "UN TIGRE" --focus 0.5,0.4 --zoom 1.5

# Contrôle sans ffmpeg : images PNG dans frames_photo/ et son en WAV
python image_split.py --image photo.jpg --answer "UN TIGRE" --frames 0,0.5,c8,answer,close,last --wav photo.wav
```

Vidéo de démonstration (tête de tigre, cadrée serré) :

```
python image_split.py --image images/tigre.jpg --answer "UN TIGRE" --focus 0.5,0.6 --zoom 1.4 --seed 0
```

## Options

| Option | Rôle |
|---|---|
| `--image` | JPG, PNG ou WEBP, toute taille. L'orientation EXIF est corrigée, la transparence reçoit un fond uni. |
| `--answer` | La réponse affichée 1,5 s à la fin. Trop longue, elle passe à la ligne ou rétrécit. |
| `--focus x,y` | Le point à garder au centre du carré : fractions de l'image (`0.5,0.5` = centre) ou pixels. |
| `--zoom` | `1` = le plus grand carré possible, `2` = deux fois plus serré. |
| `--duration` | Durée en secondes, 30 par défaut (28 à 32 conseillé). Seul le milieu s'étire. |
| `--seed` | Sens de la première découpe, sens de la lame, tonalité des notes. 0 par défaut. |
| `--frames` | Images PNG : secondes, ou `c1` à `c14` (découpe en cours), `answer`, `close`, `last`. |
| `--wav` | Le son seul, avec ses mesures (crête, saturation, raccord de boucle). |
| `--preview [fichier.png]` | Seulement la planche, sans vidéo. |
| `--out` | Nom du mp4. |

## Lire la planche

- Reconnaissable dès 64 morceaux : trop facile. Serrer le cadrage ou changer d'image.
- Encore illisible à 1024 : trop dur. Élargir le cadrage ou choisir un sujet plus contrasté.
- Le bon réglage : on commence à deviner entre 256 et 1024.

Le carré recadré doit faire au moins 256 px. En dessous de 700 px, l'image finale est un peu floue.

Sources et licences des images de test : `sources.md`.
