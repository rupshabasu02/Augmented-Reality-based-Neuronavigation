# Augmented-Reality-based-Neuronavigation
Developed a 3D MRI-based glioma segmentation system identifying whole tumor, tumor core, and enhancing tumor regions. Created a Unity-based AR application for pre-operative planning and a Python/AR-based surgical tool tracker to monitor layer-by-layer tumor removal and flag healthy tissue resection.

Except brats_segmentation_unity_updated.ipynb put all other files in a folder and load it into VSCode.

Run these 3 commands:
pip install opencv-contrib-python numpy trimesh fast-simplification
python calibrate_camera.py
python ar_resection.py

1. Show marker 0 to the camera (printed, or on your phone screen like in your video). Ideally point the camera down at it from above.
2. Drag with the mouse or use the arrow keys to turn the brain the way you want. Then press L to lock it.
3. Press G to jump to the first layer with tumour.
4. Hold the left mouse button and trace inside the yellow outline to remove the red tumour.
5. Press W or S (or scroll) to go one layer deeper or shallower.
6. Press Q to quit.


How resection actually works: the surgeon looks down at the brain through a microscope and removes tissue from the top down. In each thin layer they trace the tumour's edge and clear what's inside it, stopping at healthy brain. Their navigation shows a flat slice with "you are here", plus how much tumour is left. That's what the new file does:

1. The webcam is the microscope. The tumour is cut into 2 mm layers facing the camera. Your mouse moves within one layer, so the tip is always exactly under the cursor.
2. W/S or the scroll wheel moves one layer deeper or shallower. G jumps to the next layer that still has tumour.
3. Hold the mouse button to remove tissue with a tool of real size (3, 5 or 8 mm, switched with T). Colours on each layer:
red: tumour still to remove
yellow line: the edge to trace
black: the cavity you've removed
green: oedema margin
pink: healthy brain
orange: healthy brain you removed by mistake
4. The panel on the right says what's under the tip (tumour, margin or healthy brain), how far the nearest remaining tumour in this layer is, and the totals so far. For example: "Tumour removed 42% (59 of 140 cc)" and "Healthy brain removed 0.3 cc". A surgeon's aim is 100% and 0 cc. The screen flashes red if you cut healthy brain.
5. The bottom-left panel shows the current layer as a flat slice, like an MRI view. Beside it is a depth bar of every layer: red means tumour is left, grey means cleared.
6. M switches the target between core plus enhancing tumour (140 cc) and the whole tumour including oedema (193 cc). Z undoes a stroke.
7. E saves the tumour outline of every layer to resection_plan.csv
