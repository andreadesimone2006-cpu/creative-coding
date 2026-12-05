# creepy-face

Volto horror con lacrime di sangue fatto di caratteri ASCII, bianco osso e cremisi, davanti a una nebbia rossa che sale.
La testa si gira lentamente verso il mouse (parallasse su un rilievo finto: naso e fronte si spostano più dei bordi)
e il riflesso nelle orbite nere segue il cursore.

- La griglia si adatta allo schermo: su 1920 × 1200 sono 334 × 95 caratteri, di cui 167 × 95 per il volto.
- 32 toni di grigio: i caratteri sono scelti in base a quanto inchiostro hanno nel font.
- Contrasto locale per far uscire rughe, labbra e bordi delle orbite.

## Avvio

```
pip install numpy pygame-ce
python creepy_face.py
```

Mouse = il volto ti segue · Esc = esci

`python creepy_face.py --selftest` esegue i controlli automatici senza aprire la finestra.

L'immagine di partenza è `face.jpg`.
