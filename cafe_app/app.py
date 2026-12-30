import streamlit as st
from collections import Counter
from PIL import Image
from ultralytics import YOLO

PRICES = {'Ayam Goreng': 4.00, 'Nasi Putih': 1.50, 'Sayur': 2.00}  # RM, example values

st.title('Self-Checkout Café')
choice = st.sidebar.selectbox('Model', ['yolo11n.pt', 'yolo11s.pt'])
conf = st.sidebar.slider('Confidence', 0.1, 0.9, 0.4)
model = st.cache_resource(YOLO)(choice)

src = st.camera_input('Place your tray and take a photo') or st.file_uploader('Or upload an image', ['jpg','jpeg','png'])
if src:
    res = model(Image.open(src).convert('RGB'), conf=conf)[0]
    st.image(res.plot()[..., ::-1])
    counts = Counter(res.names[int(c)] for c in res.boxes.cls)
    if counts:
        st.table([{'Item': k, 'Qty': n, 'Unit (RM)': f'{PRICES[k]:.2f}', 'Subtotal (RM)': f'{n*PRICES[k]:.2f}'} for k, n in counts.items()])
        st.subheader(f'Total: RM {sum(n*PRICES[k] for k, n in counts.items()):.2f}')
    else:
        st.warning('No food detected.')
