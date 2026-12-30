# 🥊 AI Boxing Coach (Treinador de Boxe com Visão Computacional)

Um treinador virtual de boxe em tempo real desenvolvido em Python que utiliza a webcam para detectar vícios posturais, corrigir a guarda por voz offline e gerar relatórios de evolução técnica.

---

## 🎯 Problema Resolvido
Durante treinos de sombra (*shadowboxing*) sozinho, é comum desenvolver maus hábitos sem perceber — como baixar a mão de defesa ao desferir um soco ou esticar demais os joelhos, perdendo base e explosão. Este projeto atua como um treinador particular local, analisando a biomecânica em tempo real e fornecendo feedback imediato sem depender de internet ou sensores externos.

---

## ✨ Funcionalidades
* **Rastreamento Esquelético em Tempo Real:** Identificação de articulações (ombros, cotovelos, punhos, quadris, joelhos e tornozelos) usando **MediaPipe Tasks API (`PoseLandmarker`)**.
* **Diferenciação entre Soco e Guarda Baixa:** Cálculo trigonométrico do ângulo do cotovelo (`> 145°`) para distinguir um ataque válido de uma falha defensiva, exigindo proteção imediata da mão oposta durante o golpe.
* **Análise de Base (Postura das Pernas):** Monitoramento do ângulo interno dos joelhos para alertar quando o centro de gravidade sobe demais (`> 170°`).
* **Feedback por Voz Offline Assíncrono:** Alertas sonoros instantâneos via `pyttsx3` rodando em *threads* separadas para não comprometer o FPS da câmera.
* **Cronômetro de Rounds:** Controle automático de ciclos de treino (3 min) e descanso (1 min) com suspensão de alertas durante as pausas.
* **Relatório e Dashboard de Evolução:** Exportação automática de estatísticas por sessão em `.csv` e visualização gráfica do progresso técnico com `pandas` e `matplotlib`.

---

## 🛠️ Tecnologias Utilizadas
* **Linguagem:** Python 3.13+
* **Visão Computacional:** OpenCV (`opencv-python`) e MediaPipe (`mediapipe`)
* **Matemática e Dados:** NumPy, Pandas e Matplotlib
* **Síntese de Voz:** `pyttsx3` (Offline TTS)

---

## 🚀 Como Executar o Projeto

### 1. Clone o repositório
```bash
# Adicione https://github.com antes do caminho abaixo:
git clone lucascruzjoubi-dev/Projeto-boxe-coach.git
cd Projeto-boxe-coach
```

### 2. Instale as dependências
```bash
pip install opencv-python mediapipe numpy pyttsx3 pandas matplotlib huggingface_hub
```

### 3. Baixe o modelo oficial de Pose do MediaPipe
```bash
hf download litert-community/MediaPipe-PoseLandmarker-Lite pose_landmarker_lite.task --local-dir .
```

### 4. Inicie o Treinador Virtual
```bash
python treinador_boxe.py
```
* **Tecla `p`:** Pula imediatamente entre as fases de Treino e Descanso.
* **Tecla `q`:** Encerra a sessão, exibe o diagnóstico no terminal e salva os dados em `historico_treinos.csv`.

### 5. Visualize seus Gráficos de Evolução
Após registrar uma ou mais sessões de treino, execute:
```bash
python analise_evolucao.py
```

---

## 📂 Estrutura do Projeto
```text
Projeto-boxe-coach/
├── treinador_boxe.py          # Script principal (Câmera, IA, Voz e Rounds)
├── analise_evolucao.py        # Gerador de gráficos de desempenho
├── pose_landmarker_lite.task  # Modelo pré-treinado do MediaPipe
├── historico_treinos.csv      # Base de dados gerada automaticamente
└── README.md                  # Documentação do projeto
```

---

## 💡 Dicas para Melhor Precisão
* Posicione a webcam a uma distância em que seu corpo inteiro (incluindo os tornozelos) fique enquadrado.
* Deixe a câmera levemente na diagonal (~45°) em relação à sua base de boxe para facilitar a leitura do ângulo dos joelhos.
