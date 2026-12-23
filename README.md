# Rover Terrain Classifier

A machine learning prototype that classifies regions of **simulated lunar terrain** for rover navigation and shows the result on a map.

## Features
- Generates terrain height maps with hills, craters and rocks
- Splits each map into 1,024 regions (2 m × 2 m)
- Classifies each region with a Random Forest
- Colours the terrain green, yellow or red
- Suggests a route with Dijkstra's algorithm that avoids unsuitable regions

## Classes

| Class | Colour | Rule used to create training labels |
|---|---|---|
| Safe | Green | No limit below is exceeded |
| Potentially hazardous | Yellow | Slope > 10°, roughness > 0.05 m or step > 0.10 m |
| Unsuitable | Red | Slope > 20°, roughness > 0.12 m or step > 0.25 m |

## How it works
Height map → feature extraction (slope, roughness, maximum step, relief) → Random Forest → coloured map and route

## Project files

| File | Purpose |
|---|---|
| `terrain.py` | Terrain generation and feature extraction |
| `data.py` | Creates the labelled dataset |
| `train.py` | Trains, evaluates and saves the model |
| `app.py` | Streamlit web app |

## Run locally

```bash
pip install -r requirements.txt
python data.py
python train.py
streamlit run app.py
```

## Limitations
- The terrain is simulated, and the labels come from assumed limits. The scores do not show real-world accuracy.
- Regions are split randomly into training and test sets, so test regions come from the same maps as training regions.
- Boulders and craters are not detected as separate objects.
- The route is for demonstration and does not model the rover's size, turning or power.

## Future work
- Test on completely unseen maps
- Use real lunar elevation data
- Detect rocks and craters from images
