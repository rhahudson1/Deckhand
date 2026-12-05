# Deckhand booth stand

The cradle holds the Jetson at a 6° pitch beside the decks. Four short corner stops locate its base, and an open center gives underside components clearance. A side tab has two cable-tie stations. The separate saddle can hold a microphone with a cylindrical body.

![The exported Jetson cradle and microphone saddle](print-preview.png)

| Printable part | Footprint × height | Solid CAD volume |
| --- | --- | --- |
| [Jetson cradle](jetson-cradle.stl) | 138.00 × 106.99 × 19.62 mm | 112.85 cm³ |
| [Microphone saddle](microphone-saddle.stl) | 47.20 × 38.00 × 12.81 mm | 17.18 cm³ |

The CAD volume includes the entire enclosed material region. Use the slicer for filament consumption at your chosen infill. Both shipped STLs passed saved-mesh checks for a single connected, watertight, consistently oriented solid of positive volume. Physical fit, strength and stability with the actual cables still require a printed trial.

## Measure the kit

The default carrier envelope is 103 × 90.5 mm, from figure 4-2 of NVIDIA's carrier-board specification. The pocket adds 1.5 mm clearance on each side. Cases, feet and connector overhangs can change the resting footprint. [NVIDIA carrier-board specification](https://developer.nvidia.com/downloads/assets/embedded/secure/jetson/orin_nano/docs/jetson_orin_nano_devkit_carrier_board_specification_sp.pdf)

1. Measure the rigid base or enclosure at the height of the corner stops, and check plug clearances in the first 11 mm of each corner. The shorter end of the printed wedge is the front.
2. Check that the original feet or solid base land on the 18 mm support rails. Keep PCB solder joints and underside component packages clear of the rails. For a bare PCB, fit a suitable standoff base first and size the pocket to that base. The removable board should sit flat without flexing.
3. For the optional saddle, measure the microphone handle where the strap will sit. The supplied saddle fits a nominal 24 mm cylindrical section. A separate base lets you position the microphone away from the Jetson fan; keep the strap behind its grille.

## Print and assemble

Import the STL in millimeters at 100% scale. Print on its flat underside with the pocket or concave saddle facing up. PETG, a 0.4 mm nozzle, 0.2 mm layers, four walls, four top/bottom layers and 20% infill are starting settings. The tie channels have a 5.6 mm bridge. Check it in the slicer preview before printing. A slicer cut at the front corners can provide a quick fit coupon.

Thread a tie up through one opening and down the neighboring opening. The underside has a 1.8 mm recess for the strap. Place the tie head on top and fasten around the **cable jacket** with a little slack at the connector. Each pair accepts a strap up to 4 mm wide. The saddle uses the same threading around the microphone body. Verify the stand sits level, the cable does not lift it, and the fan and connectors remain accessible with the Jetson seated.

## Customize the dimensions

[The generator](generate.py) accepts dimensions in millimeters. Run it on a development computer with Python 3.11, NumPy, manifold3d 3.5.5 and trimesh 5.2.2. These libraries are only needed to regenerate the STLs.

```sh
python3 -m venv .cad-venv
.cad-venv/bin/pip install numpy manifold3d==3.5.5 trimesh==5.2.2
.cad-venv/bin/python hardware/generate.py --width 103 --depth 90.5 --gap 1.5 \
  --rail 18 --stop 4 --angle 6 --mic-diameter 24 --out /tmp/deckhand-fit
```

`--width` and `--depth` describe the actual device. Depth follows the inclined seat. `--gap` is clearance per side. `--rail` changes the support width around the ventilation opening. `--stop` changes the height of the four corner lips. `--angle` sets pitch in degrees. `--mic-diameter` sets the nominal handle diameter. The generator checks each exported STL and reports its size and volume.
