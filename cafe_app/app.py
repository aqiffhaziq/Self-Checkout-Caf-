import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

APP_DIR = Path(__file__).parent  # folder containing app.py and the models
MODELS = ['yolo11n.pt', 'yolo11s.pt']
# Simulated prices in RM. Unit: chicken = 1 piece, rice and vegetables = 1 serving.
PRICES = {'Ayam Goreng': 4.00, 'Nasi Putih': 1.50, 'Sayur': 2.00}


@st.cache_resource
def load(path):
    weights = APP_DIR / path
    if not weights.exists():
        st.error(f'{path} is missing. Put it in the same folder as app.py.')
        st.stop()
    model = YOLO(weights)
    model(np.zeros((640, 640, 3), np.uint8), verbose=False)  # warm-up for fair timing
    return model


def detect(model, frame, conf):
    r = model(frame, conf=conf, verbose=False)[0]
    counts = Counter(r.names[int(c)] for c in r.boxes.cls)
    return counts, r.plot(), r.speed['inference']


def total(counts):
    return sum(n * PRICES[k] for k, n in counts.items())


def show_bill(counts):
    if not counts:
        st.warning('No food detected.')
        return
    st.table([{'Item': k, 'Qty': counts[k], 'Unit price (RM)': f'{PRICES[k]:.2f}',
               'Subtotal (RM)': f'{counts[k] * PRICES[k]:.2f}'} for k in PRICES if counts[k]])
    st.subheader(f'Total: RM {total(counts):.2f}')


def run_video(model, path, conf):
    """One video = one tray. The bill uses the median count per class, never the sum of frames."""
    cap = cv2.VideoCapture(path)
    view = st.empty()
    history, times, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % 5 == 0:  # every 5th frame
            counts, plot, ms = detect(model, frame, conf)
            history.append(counts)
            times.append(ms)
            view.image(plot, channels='BGR')
        i += 1
    cap.release()
    if not history:
        return Counter(), 0.0
    final = Counter({k: int(np.median([h[k] for h in history]) + 0.5) for k in PRICES})
    return +final, float(np.mean(times))


st.title('Self-Checkout Café')
conf = st.sidebar.slider('Confidence', 0.1, 0.9, 0.4)
mode = st.sidebar.radio('Mode', ['Checkout', 'Model testing'])
source = st.sidebar.radio('Input', ['Image', 'Video', 'Camera'])

if source == 'Camera':
    file = st.camera_input('Place your tray and take a photo')
else:
    types = ['jpg', 'jpeg', 'png'] if source == 'Image' else ['mp4', 'mov', 'avi']
    file = st.file_uploader(f'Upload {source.lower()} of one tray', types)

names = MODELS if mode == 'Model testing' else [st.sidebar.selectbox('Model', MODELS)]

truth = None
if mode == 'Model testing':
    st.write('Enter what is really on the tray:')
    truth = Counter({k: st.number_input(k, 0, 50, 0) for k in PRICES})

if file and st.button('Run'):
    if source == 'Video':
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.' + file.name.split('.')[-1])
        tmp.write(file.getvalue())
        tmp.close()
    for name in names:
        model = load(name)
        st.header(name)
        if source == 'Video':
            counts, ms = run_video(model, tmp.name, conf)
        else:
            counts, plot, ms = detect(model, Image.open(file).convert('RGB'), conf)
            st.image(plot, channels='BGR')
        show_bill(counts)
        st.caption(f'Inference: {ms:.1f} ms per frame')
        if truth is not None:
            errors = sum(abs(truth[k] - counts[k]) for k in PRICES)
            st.session_state.setdefault('log', {})[(file.name, source, conf, name)] = {
                'input': file.name, 'type': source, 'conf': conf, 'model': name,
                'count_error': errors, 'items_correct': errors == 0,
                'bill_correct': abs(total(counts) - total(truth)) < 0.005,
                'inference_ms': round(ms, 1)}

if mode == 'Model testing' and st.session_state.get('log'):
    log = pd.DataFrame(st.session_state['log'].values())
    st.header('Test results')
    st.dataframe(log)
    st.write('Averages per model (items_correct and bill_correct are fractions):')
    st.dataframe(log.groupby('model')[['count_error', 'items_correct', 'bill_correct', 'inference_ms']].mean())
    st.download_button('Download results CSV', log.to_csv(index=False), 'test_results.csv')
