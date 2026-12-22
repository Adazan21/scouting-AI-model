# Using the Pollen Scanner

**Caution, first.** The detector misses pollen sacs, and it sometimes marks things that are not
sacs. A photo or video that comes back "clear" is not proof that the plants in it are clear. Use
the scanner to help you decide where to look first. Do not rely on it alone: keep walking the
field and checking plants by eye.

## Starting it

Open the project folder and double-click **Pollen Scanner.bat**. A small window opens with three
big buttons. Nothing is sent over the internet; everything runs on this computer.

If a black window appears saying the Python environment is missing, the project has not been set
up on this computer yet (or the `.venv-rocm` folder was not copied with it).

## The three buttons

### Check a folder of photos

1. Press the button and choose the folder that holds your photos (for example the folder copied
   from the drone's memory card). Photos in folders inside it are checked too.
2. The window shows "Checked photo 3 of 120, about 4m10s left" and a progress bar. The box
   underneath lists each photo as it is checked.
3. When it finishes, the report opens in your web browser by itself.

### Check a video

1. Press the button and choose the video file.
2. The window shows how much of the video has been checked and roughly how long is left. About
   three pictures per second of video are checked.
3. When it finishes, the report opens in your web browser by itself.

### Open the live camera page

1. Press the button. The window says it is starting; getting the detector ready can take a minute.
2. Your browser opens the page (`http://localhost:8000`), where you can use a camera or check
   single photos.
3. When you are done, press **Stop the server**, or simply close the Pollen Scanner window.

Only one thing runs at a time: while a check or the camera page is running, the three big buttons
are greyed out.

## The other buttons

- **Cancel** stops the check that is running. For a folder of photos, a report of the photos
  checked before you stopped is still written (press **Open report**). A cancelled video check
  writes no report.
- **Stop the server** stops the camera page.
- **Open folder** opens the folder holding the results of the last check.
- **Open report** opens the last report again.

Closing the window stops whatever it started.

## Where the results go

Every check gets its own new folder inside the project's `scans` folder, named with the date and
time, for example `scans\2026-08-14_10-32-05_photos_field3`. Your photos and videos are never
changed. You can delete old folders in `scans` whenever you like.

## What the report shows

**Photo folder report**

- How many photos were checked, and how many were flagged: "pollen detected" (red) or "possible,
  look closer" (amber).
- A map with one dot per photo, north at the top, with a scale bar. Red and amber dots are the
  flagged photos; click one to jump to it. The map only appears if the photos carry a GPS position
  (drone photos normally do). Photos without GPS are listed by file name only.
- For each flagged photo: the marked-up picture, a close-up of each cluster of sacs, how confident
  the detector was, the GPS position with an "open in maps" link, and the time the photo was taken.
- A list of any files that could not be read.

The same folder also holds `results.csv` (opens in Excel) and `flagged.kml` (opens in Google
Earth).

**Video report**

- A headline such as "2 pollen sightings in 4 min of video".
- For each sighting: the time in the video where it starts and ends, the clearest picture with the
  sacs outlined, and how confident the detector was.
- Times are positions in the video. Videos carry no GPS position here, so match the times against
  your flight to find the place.

The folder also holds `annotated.mp4`, a copy of the checked pictures with the markings drawn on.

## How long things take

- **Folder of photos:** not measured. The window shows its own estimate of the time left once the
  first few photos are done. Bigger photos take longer.
- **Video:** not measured. The window shows an estimate of the time left while it runs.
- **Starting the camera page:** not measured; expect it to take a while the first time, because
  the detector has to be loaded.

## Messages you may see

| Message | What it means |
| --- | --- |
| No photos found in that folder | The folder has no JPG, PNG or TIFF files in it. Choose the folder that holds the photo files themselves. |
| The graphics card is busy with another job | Something else on this computer is using the graphics card. The check starts by itself when that job finishes. You can leave the window open, or press Cancel and try later. |
| The detector's model file is missing | The file `models\pollen_yolo11s_1280.pt` is not in the project folder. |
| That video file could not be opened | The video is damaged or in a format this computer cannot read. |
| The camera page was already running | It was started some other way. The page is opened, but this window will not stop it. |
| ... stopped because of a problem | Something unexpected happened. The last lines in the box at the bottom of the window say what; pass them on to whoever looks after the project. |
