import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import threading
import pyttsx3
import csv
import os
from datetime import datetime

TEMPO_ROUND = 180
TEMPO_DESCANSO = 60

def falar_alerta(texto):
    def run():
        engine = pyttsx3.init()
        engine.setProperty('rate', 195)
        engine.say(texto)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

def calcular_angulo(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radianos = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angulo = np.abs(radianos * 180.0 / np.pi)
    if angulo > 180.0:
        angulo = 360 - angulo
    return angulo

def gerar_relatorio_final(stats, duracao_total_seg):
    minutos_totais = int(duracao_total_seg // 60)
    segundos_totais = int(duracao_total_seg % 60)
    total_socos = stats["socos_esq"] + stats["socos_dir"]

    falhas_dict = {
        "Baixar a guarda esquerda": stats["falha_guarda_esq"],
        "Baixar a guarda direita": stats["falha_guarda_dir"],
        "Esticar os joelhos": stats["falha_joelhos"]
    }
    pior_habito = max(falhas_dict, key=falhas_dict.get)
    if falhas_dict[pior_habito] == 0:
        pior_habito = "Nenhum! Postura impecavel."

    data_hora = datetime.now().strftime("%d/%m/%Y %H:%M")

    print("\n" + "=" * 45)
    print(f"   RELATORIO DO TREINO - {data_hora}")
    print("=" * 45)
    print(f"Duracao total:      {minutos_totais:02d}m {segundos_totais:02d}s")
    print(f"Rounds iniciados:   {stats['rounds']}")
    print("-" * 45)
    print(f"Total de Golpes:    {total_socos} (Esq: {stats['socos_esq']} | Dir: {stats['socos_dir']})")
    print(f"Guarda Esq. Baixa:  {stats['falha_guarda_esq']} vezes")
    print(f"Guarda Dir. Baixa:  {stats['falha_guarda_dir']} vezes")
    print(f"Joelhos Esticados:  {stats['falha_joelhos']} vezes")
    print("-" * 45)
    print(f"Foco para o proximo treino: {pior_habito}")
    print("=" * 45 + "\n")

    arquivo_csv = "historico_treinos.csv"
    arquivo_existe = os.path.exists(arquivo_csv)

    with open(arquivo_csv, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        if not arquivo_existe:
            writer.writerow([
                "Data_Hora", "Duracao_Seg", "Rounds",
                "Socos_Esq", "Socos_Dir", "Total_Socos",
                "Falha_Guarda_Esq", "Falha_Guarda_Dir", "Falha_Joelhos", "Foco_Melhoria"
            ])
        writer.writerow([
            data_hora, int(duracao_total_seg), stats["rounds"],
            stats["socos_esq"], stats["socos_dir"], total_socos,
            stats["falha_guarda_esq"], stats["falha_guarda_dir"], stats["falha_joelhos"], pior_habito
        ])
    print(f"Historico salvo em '{arquivo_csv}'.")

base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.PoseLandmarker.create_from_options(options)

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

ultimo_alerta = 0
intervalo_alerta = 3.5
tolerancia_segundos = 0.4
inicio_erro_esq = None
inicio_erro_dir = None

stats = {
    "rounds": 1,
    "socos_esq": 0,
    "socos_dir": 0,
    "falha_guarda_esq": 0,
    "falha_guarda_dir": 0,
    "falha_joelhos": 0
}

em_soco_esq = False
em_soco_dir = False
em_falha_esq = False
em_falha_dir = False
em_falha_joelho = False

estado_treino = "TREINO"
inicio_sessao = time.time()
inicio_fase = inicio_sessao
aviso_10s_dado = False

falar_alerta(f"Round {stats['rounds']}. Comecou!")
print("Controles: 'q' para encerrar e gerar relatorio | 'p' para pular fase")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    altura, largura, _ = frame.shape
    agora = time.time()

    duracao_fase = TEMPO_ROUND if estado_treino == "TREINO" else TEMPO_DESCANSO
    tempo_decorrido = agora - inicio_fase
    tempo_restante = max(0, int(duracao_fase - tempo_decorrido))

    if tempo_restante == 10 and not aviso_10s_dado:
        falar_alerta("Dez segundos!")
        aviso_10s_dado = True

    if tempo_restante == 0:
        aviso_10s_dado = False
        inicio_fase = agora
        inicio_erro_esq = None
        inicio_erro_dir = None

        if estado_treino == "TREINO":
            estado_treino = "DESCANSO"
            falar_alerta("Fim do round! Descansa.")
        else:
            stats["rounds"] += 1
            estado_treino = "TREINO"
            falar_alerta(f"Round {stats['rounds']}. Luta!")

    minutos = tempo_restante // 60
    segundos = tempo_restante % 60
    relogio_str = f"{minutos:02d}:{segundos:02d}"

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int(agora * 1000)

    results = detector.detect_for_video(mp_image, timestamp_ms)

    status_texto = "DESCANSO - RELAXE A GUARDA" if estado_treino == "DESCANSO" else "POSTURA E GUARDA OK"
    cor_status = (255, 180, 0) if estado_treino == "DESCANSO" else (0, 255, 0)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]

        for p1, p2 in CONEXOES:
            x1, y1 = int(landmarks[p1].x * largura), int(landmarks[p1].y * altura)
            x2, y2 = int(landmarks[p2].x * largura), int(landmarks[p2].y * altura)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

        for idx in [OMB_ESQ, OMB_DIR, COT_ESQ, COT_DIR, PUN_ESQ, PUN_DIR, JOE_ESQ, JOE_DIR]:
            cx, cy = int(landmarks[idx].x * largura), int(landmarks[idx].y * altura)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

        if estado_treino == "TREINO":
            omb_dir_real = [landmarks[OMB_ESQ].x, landmarks[OMB_ESQ].y]
            cot_dir_real = [landmarks[COT_ESQ].x, landmarks[COT_ESQ].y]
            pun_dir_real = [landmarks[PUN_ESQ].x, landmarks[PUN_ESQ].y]

            omb_esq_real = [landmarks[OMB_DIR].x, landmarks[OMB_DIR].y]
            cot_esq_real = [landmarks[COT_DIR].x, landmarks[COT_DIR].y]
            pun_esq_real = [landmarks[PUN_DIR].x, landmarks[PUN_DIR].y]

            ang_cot_dir = calcular_angulo(omb_dir_real, cot_dir_real, pun_dir_real)
            ang_cot_esq = calcular_angulo(omb_esq_real, cot_esq_real, pun_esq_real)

            socando_dir = (ang_cot_dir > 145) and (pun_dir_real[1] < omb_dir_real[1] + 0.12)
            socando_esq = (ang_cot_esq > 145) and (pun_esq_real[1] < omb_esq_real[1] + 0.12)

            if socando_esq and not em_soco_esq:
                stats["socos_esq"] += 1
            em_soco_esq = socando_esq

            if socando_dir and not em_soco_dir:
                stats["socos_dir"] += 1
            em_soco_dir = socando_dir

            erro_dir_bruto = (pun_dir_real[1] > omb_dir_real[1]) and not socando_dir
            erro_esq_bruto = (pun_esq_real[1] > omb_esq_real[1]) and not socando_esq

            tol_atual_dir = 0.1 if socando_esq else tolerancia_segundos
            tol_atual_esq = 0.1 if socando_dir else tolerancia_segundos

            if erro_dir_bruto:
                if inicio_erro_dir is None:
                    inicio_erro_dir = agora
                guarda_dir_confirmada = (agora - inicio_erro_dir) >= tol_atual_dir
            else:
                inicio_erro_dir = None
                guarda_dir_confirmada = False

            if erro_esq_bruto:
                if inicio_erro_esq is None:
                    inicio_erro_esq = agora
                guarda_esq_confirmada = (agora - inicio_erro_esq) >= tol_atual_esq
            else:
                inicio_erro_esq = None
                guarda_esq_confirmada = False

            if guarda_esq_confirmada and not em_falha_esq:
                stats["falha_guarda_esq"] += 1
            em_falha_esq = guarda_esq_confirmada

            if guarda_dir_confirmada and not em_falha_dir:
                stats["falha_guarda_dir"] += 1
            em_falha_dir = guarda_dir_confirmada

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

            if pernas_esticadas and not em_falha_joelho:
                stats["falha_joelhos"] += 1
            em_falha_joelho = pernas_esticadas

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
                cor_status = (255, 200, 0)
                lado_soco = "ESQUERDA" if socando_esq else "DIREITA"
                status_texto = f"ATAQUE ({lado_soco}) - GUARDA PROTEGIDA!"

            if mensagem_voz and (agora - ultimo_alerta > intervalo_alerta):
                falar_alerta(mensagem_voz)
                ultimo_alerta = agora

    cv2.rectangle(frame, (0, 0), (largura, 45), (0, 0, 0), -1)
    cv2.putText(frame, status_texto, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, cor_status, 2)

    total_socos_live = stats["socos_esq"] + stats["socos_dir"]
    total_falhas_live = stats["falha_guarda_esq"] + stats["falha_guarda_dir"] + stats["falha_joelhos"]
    placar_txt = f"Golpes: {total_socos_live} | Falhas: {total_falhas_live}"
    cv2.putText(frame, placar_txt, (largura - 260, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

    cv2.rectangle(frame, (0, altura - 50), (largura, altura), (20, 20, 20), -1)
    cor_relogio = (0, 255, 0) if estado_treino == "TREINO" else (255, 180, 0)
    info_round = f"ROUND {stats['rounds']} | {estado_treino}: {relogio_str}"
    cv2.putText(frame, info_round, (15, altura - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.85, cor_relogio, 2)

    cv2.imshow("Treinador de Boxe IA", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord('q'):
        break
    elif tecla == ord('p'):
        inicio_fase = agora - duracao_fase

duracao_total = time.time() - inicio_sessao
detector.close()
cap.release()
cv2.destroyAllWindows()

gerar_relatorio_final(stats, duracao_total)
