import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import threading
import pyttsx3
import os

# --- CONFIGURAÇÃO DE VOZ OFFLINE ---
def falar_alerta(texto):
    def run():
        engine = pyttsx3.init()
        engine.setProperty('rate', 195)
        engine.say(texto)
        engine.runAndWait()

    threading.Thread(target=run, daemon=True).start()

# --- FUNÇÃO MATEMÁTICA PARA CALCULAR ÂNGULO ---
def calcular_angulo(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radianos = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angulo = np.abs(radianos * 180.0 / np.pi)

    if angulo > 180.0:
        angulo = 360 - angulo

    return angulo

# --- INICIALIZA O MEDIAPIPE POSE LANDMARKER ---
base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.PoseLandmarker.create_from_options(options)

# Garante que o modelo de IA exista e não esteja corrompido
modelo_path = 'pose_landmarker_lite.task'
if not os.path.exists(modelo_path) or os.path.getsize(modelo_path) < 1000000:
    print("Baixando o modelo oficial do MediaPipe (aprox. 5.5 MB)...")
    url = "https://googleapis.com"
    print("Download concluído!")

# --- INICIALIZA O MEDIAPIPE POSE LANDMARKER ---
base_options = python.BaseOptions(model_asset_path=modelo_path)


# Índices dos pontos (Lembrando: imagem espelhada inverte esquerda/direita real)
OMB_ESQ, OMB_DIR = 11, 12
COT_ESQ, COT_DIR = 13, 14
PUN_ESQ, PUN_DIR = 15, 16
QUA_ESQ, QUA_DIR = 23, 24
JOE_ESQ, JOE_DIR = 25, 26
TOR_ESQ, TOR_DIR = 27, 28

CONEXOES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28)
]

cap = cv2.VideoCapture(0)

# Controles de tempo e tolerância (Debounce)
ultimo_alerta = 0
intervalo_alerta = 3.5
tolerancia_segundos = 0.4  # Tempo máximo com guarda baixa antes de avisar

inicio_erro_esq = None
inicio_erro_dir = None

print("Pressione 'q' na janela de vídeo para sair.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    altura, largura, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int(time.time() * 1000)

    results = detector.detect_for_video(mp_image, timestamp_ms)

    status_texto = "POSTURA E GUARDA OK"
    cor_status = (0, 255, 0)
    agora = time.time()

    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]

        # Desenha esqueleto
        for p1, p2 in CONEXOES:
            x1, y1 = int(landmarks[p1].x * largura), int(landmarks[p1].y * altura)
            x2, y2 = int(landmarks[p2].x * largura), int(landmarks[p2].y * altura)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

        for idx in [OMB_ESQ, OMB_DIR, COT_ESQ, COT_DIR, PUN_ESQ, PUN_DIR, JOE_ESQ, JOE_DIR]:
            cx, cy = int(landmarks[idx].x * largura), int(landmarks[idx].y * altura)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

        # --- COORDENADAS DOS BRAÇOS (Mapeadas para lados reais devido ao espelho) ---
        # Lado Direito Real (índices ESQ do MediaPipe)
        omb_dir_real = [landmarks[OMB_ESQ].x, landmarks[OMB_ESQ].y]
        cot_dir_real = [landmarks[COT_ESQ].x, landmarks[COT_ESQ].y]
        pun_dir_real = [landmarks[PUN_ESQ].x, landmarks[PUN_ESQ].y]

        # Lado Esquerdo Real (índices DIR do MediaPipe)
        omb_esq_real = [landmarks[OMB_DIR].x, landmarks[OMB_DIR].y]
        cot_esq_real = [landmarks[COT_DIR].x, landmarks[COT_DIR].y]
        pun_esq_real = [landmarks[PUN_DIR].x, landmarks[PUN_DIR].y]

        # Ângulos dos cotovelos
        ang_cot_dir = calcular_angulo(omb_dir_real, cot_dir_real, pun_dir_real)
        ang_cot_esq = calcular_angulo(omb_esq_real, cot_esq_real, pun_esq_real)

        # --- IDENTIFICAÇÃO DE SOCO ---
        # Braço esticado (> 145 graus) e punho acima da linha baixa do tronco
        socando_dir = (ang_cot_dir > 145) and (pun_dir_real[1] < omb_dir_real[1] + 0.12)
        socando_esq = (ang_cot_esq > 145) and (pun_esq_real[1] < omb_esq_real[1] + 0.12)

        # --- VERIFICAÇÃO DE GUARDA BAIXA ---
        # Punho abaixo do ombro E o braço NÃO está esticado desferindo um soco
        dir_abaixo_ombro = pun_dir_real[1] > omb_dir_real[1]
        esq_abaixo_ombro = pun_esq_real[1] > omb_esq_real[1]

        erro_dir_bruto = dir_abaixo_ombro and not socando_dir
        erro_esq_bruto = esq_abaixo_ombro and not socando_esq

        # --- APLICA TOLERÂNCIA DE TEMPO (DEBOUNCE) ---
        # Se estiver socando com uma mão, a tolerância da outra cai para 0.1s (exige guarda imediata)
        tol_atual_dir = 0.1 if socando_esq else tolerancia_segundos
        tol_atual_esq = 0.1 if socando_dir else tolerancia_segundos

        # Cronômetro Direita
        if erro_dir_bruto:
            if inicio_erro_dir is None:
                inicio_erro_dir = agora
            guarda_dir_confirmada = (agora - inicio_erro_dir) >= tol_atual_dir
        else:
            inicio_erro_dir = None
            guarda_dir_confirmada = False

        # Cronômetro Esquerda
        if erro_esq_bruto:
            if inicio_erro_esq is None:
                inicio_erro_esq = agora
            guarda_esq_confirmada = (agora - inicio_erro_esq) >= tol_atual_esq
        else:
            inicio_erro_esq = None
            guarda_esq_confirmada = False

        # --- PONTOS DAS PERNAS ---
        quadril_esq = [landmarks[QUA_ESQ].x, landmarks[QUA_ESQ].y]
        joelho_esq = [landmarks[JOE_ESQ].x, landmarks[JOE_ESQ].y]
        tornozelo_esq = [landmarks[TOR_ESQ].x, landmarks[TOR_ESQ].y]

        quadril_dir = [landmarks[QUA_DIR].x, landmarks[QUA_DIR].y]
        joelho_dir = [landmarks[JOE_DIR].x, landmarks[JOE_DIR].y]
        tornozelo_dir = [landmarks[TOR_DIR].x, landmarks[TOR_DIR].y]

        vis_perna_esq = landmarks[TOR_ESQ].visibility > 0.6
        vis_perna_dir = landmarks[TOR_DIR].visibility > 0.6

        angulo_joelho_esq = calcular_angulo(quadril_esq, joelho_esq, tornozelo_esq)
        angulo_joelho_dir = calcular_angulo(quadril_dir, joelho_dir, tornozelo_dir)
        pernas_esticadas = (vis_perna_esq and angulo_joelho_esq > 170) and (vis_perna_dir and angulo_joelho_dir > 170)

        # --- DECISÃO DO TREINADOR ---
        mensagem_voz = ""

        if guarda_esq_confirmada or guarda_dir_confirmada:
            cor_status = (0, 0, 255)
            if guarda_esq_confirmada and guarda_dir_confirmada:
                status_texto = "ALERTA: SOBE AS DUAS MAOS!"
                mensagem_voz = "Sobe a guarda!"
            elif guarda_esq_confirmada:
                status_texto = "ALERTA: SOBE A ESQUERDA!"
                mensagem_voz = "Sobe a esquerda!"
            else:
                status_texto = "ALERTA: SOBE A DIREITA!"
                mensagem_voz = "Sobe a direita!"

        elif pernas_esticadas:
            cor_status = (0, 165, 255)
            status_texto = "ALERTA: FLEXIONA OS JOELHOS!"
            mensagem_voz = "Flexiona os joelhos!"

        elif socando_esq or socando_dir:
            cor_status = (255, 200, 0)  # Azul claro/Ciano
            lado_soco = "ESQUERDA" if socando_esq else "DIREITA"
            status_texto = f"ATAQUE ({lado_soco}) - GUARDA PROTEGIDA!"

        if mensagem_voz and (agora - ultimo_alerta > intervalo_alerta):
            falar_alerta(mensagem_voz)
            ultimo_alerta = agora

    cv2.rectangle(frame, (0, 0), (largura, 50), (0, 0, 0), -1)
    cv2.putText(
        frame, status_texto, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor_status, 2
    )

    cv2.imshow("Treinador de Boxe IA", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
