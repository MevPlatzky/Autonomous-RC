# Your Own Signs

1. Print or draw the signs. Take one picture of each, straight from the front, on a plain background of another colour.
2. Put the pictures in a folder called `my_signs` (git ignores it) with a list `signs.yaml`:

   ```yaml
   signs:
     - {name: stop, meaning: stop, picture: stop.jpg, width_cm: 3.5}
     - {name: slow_20, meaning: speed_limit, value: 20, picture: limit20.png, width_cm: 3.5}
     - {name: school, meaning: warning, picture: school.png, width_cm: 4}
   ```

   Meanings: `stop`, `speed_limit` (needs a `value`; 30 means 0.15 m/s), `end_limit`, `warning`, `parking`.
   `width_cm` is the real width of the sign. The car uses it to work out how far away the sign is, so measure it.
3. Make training pictures: the signs are pasted into real films of the car, at many distances, angles and brightnesses.

   ```powershell
   python scripts/make_sign_dataset.py --signs my_signs --films "runs/live_*/original.mp4" --count 3000 --out datasets/signs
   ```
4. Train on the computer with the graphics card:

   ```powershell
   yolo detect train model=yolo26n.pt data=datasets/signs/data.yaml imgsz=960 epochs=60 fliplr=0
   ```

   `fliplr=0` matters: a mirrored sign is a different sign.
5. Test on films of the real signs before the car may use it. Good results on pasted pictures do not prove that it reads printed signs in lamp light.

New signs need new training, but no new code: the traffic rules only know meanings.
