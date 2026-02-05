import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

# Configuración
st.set_page_config(page_title="MNIST Digit Recognizer", layout="wide")

st.title("🔢 Reconocimiento de Dígitos (Dibuja el número)")
st.write("Dibuja un número del 0 al 9 en el recuadro y la IA adivinará cuál es.")

# Cargar modelo
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('modelo_mnistV2.keras')

try:
    model = load_model()
except Exception as e:
    st.error(f"Error cargando modelo: {e}")

col1, col2 = st.columns([1, 1])

with col1:
    st.write("👇 **Dibuja aquí (grande y centrado):**")
    # Crear el lienzo para dibujar
    canvas_result = st_canvas(
        fill_color="black",  # Color de fondo
        stroke_width=20,     # Grosor del pincel (IMPORTANTE: MNIST usa trazo grueso)
        stroke_color="white",# Pintamos en blanco
        background_color="black", # Fondo negro (como MNIST original)
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )
    st.caption("Usa el botón de la papelera 🗑️ en la esquina del lienzo para borrar.")

with col2:
    if canvas_result.image_data is not None:
        # 1. Obtener la imagen del canvas
        img_array = canvas_result.image_data.astype('uint8')
        
        # 2. Convertir a imagen PIL y a escala de grises
        img = Image.fromarray(img_array)
        img = img.convert('L') # Escala de grises
        
        # 3. Redimensionar de 280x280 a 28x28 (Tamaño modelo)
        img_resized = img.resize((28, 28))
        
        # Mostrar lo que ve la IA
        st.write("👁️ **Lo que ve la IA (28x28 píxeles):**")
        st.image(img_resized, width=150)
        
        # 4. Preprocesar para el modelo
        img_final = np.array(img_resized)
        img_final = img_final.reshape(1, 784).astype('float32') / 255
        
        # Botón de predicción automática o manual
        if st.button('🔮 Predecir Dibujo'):
            # Verificar si se ha dibujado algo (si la imagen no es toda negra)
            if np.max(img_final) == 0:
                st.warning("¡El lienzo está vacío! Dibuja algo primero.")
            else:
                prediction = model.predict(img_final)
                digit = np.argmax(prediction)
                confidence = np.max(prediction) * 100
                
                st.markdown(f"## Es un: **{digit}**")
                st.info(f"Confianza: {confidence:.2f}%")
                st.bar_chart(prediction[0])
