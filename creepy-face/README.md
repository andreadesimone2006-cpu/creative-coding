# creepy-face

Volto horror con lacrime di sangue fatto di caratteri ASCII, bianco osso e cremisi, davanti a una nebbia rossa che sale.
Guarda nella webcam e copia i tuoi movimenti come uno specchio:

- testa che gira, si alza/abbassa e si inclina;
- palpebre (ogni occhio per conto suo): la pelle scende sull'orbita nera;
- sguardo: il riflesso nelle orbite va dove guardi;
- bocca che si apre, sorriso e broncio (ogni angolo per conto suo), sopracciglia su e giù.

Il volto viene riconosciuto da [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
(478 punti + 52 espressioni). Il modello (~4 MB) si scarica da Google la prima volta in `face_landmarker.task`.
Le immagini della webcam restano sul computer: non vengono salvate né inviate.

## Avvio

```
pip install numpy pygame-ce mediapipe
python creepy_face.py
```

Mettiti davanti alla webcam e guarda dritto lo schermo: dopo un attimo quella posa diventa "dritto".
C = ricalibra · Esc = esci

Senza webcam (o se Windows ne blocca l'accesso) il volto segue il mouse.

`python creepy_face.py --selftest` esegue i controlli automatici senza aprire la finestra né la webcam.

## Note

- La griglia si adatta allo schermo: su 1920 × 1200 sono 334 × 95 caratteri, di cui 167 × 95 per il volto.
- 32 toni di grigio: i caratteri sono scelti in base a quanto inchiostro hanno nel font.
- Al buio l'immagine della webcam viene schiarita prima del riconoscimento.
- L'immagine di partenza è `face.jpg`.
