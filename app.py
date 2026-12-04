import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import sqlite3
from datetime import datetime
import os

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌱",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "modelo",
    "modelo_mobilenet.h5"
)

DB_DIR = os.path.join(BASE_DIR, "banco")
DB_PATH = os.path.join(DB_DIR, "diagnostico_agricola.db")

os.makedirs(DB_DIR, exist_ok=True)

col1, col2, col3 = st.columns([1,2,1])

with col2:
    st.image("logo.png", width=250)

st.title("🌱 Diagnóstico Agrícola com IA 🌱")
st.markdown("TCC - Michely Federovicz")

aba1, aba2 = st.tabs(["🔍 Diagnóstico", "📋 Histórico"])

if not os.path.exists(MODEL_PATH):
    st.error("Modelo não encontrado. Treine o modelo primeiro.")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)

classes = [
"Ácaros",
"Estresse hídrico",
"Formiga cortadeira",
"Lagartas",
"Planta saudável",
"Pulgões"
]

recomendacoes = {
"Ácaros":"""
O que isso causa: Os ácaros alimentam-se da seiva das folhas, provocando manchas amareladas, aspecto ressecado e redução da capacidade fotossintética da planta. Em infestações mais severas, podem comprometer o desenvolvimento e a produtividade da cultura.

O que fazer agora:
    - Aumentar a umidade do ambiente, quando possível.
    - Lavar as folhas para reduzir a população inicial de ácaros.
    - Remover folhas severamente atacadas para evitar a disseminação da infestação.

Manejo preventivo:
    - Evitar o estresse hídrico da planta.
    - Reduzir o acúmulo de poeira no ambiente de cultivo.
    - Manter irrigação e manejo nutricional adequados.
    - Monitorar periodicamente a lavoura para identificar novos focos de infestação.

Atenção: Caso os sintomas persistam ou a infestação aumente, recomenda-se a avaliação técnica para definição das medidas de controle mais adequadas.
""",

"Estresse hídrico":"""
O que isso causa: O estresse hídrico ocorre quando a planta recebe água em quantidade insuficiente ou excessiva, podendo causar amarelecimento das folhas, redução do crescimento, ficar murcha e diminuir a produtividade.

O que fazer agora:
    - Verificar a umidade do solo antes de realizar a irrigação.
    - Ajustar a frequência e o volume de água conforme a necessidade da cultura.
    - Evitar irrigar nos horários de maior temperatura para reduzir perdas por evaporação.
    - Observar se há sinais de encharcamento ou deficiência de drenagem.

Manejo preventivo:
    - Utilizar cobertura vegetal (palhada) para conservar a umidade do solo.
    - Melhorar a capacidade de retenção de água por meio de práticas adequadas de manejo do solo.
    - Evitar a compactação do solo, favorecendo a infiltração e o desenvolvimento das raízes.
    - Monitorar periodicamente as condições de umidade do solo e da cultura.

Observação: Pequenos ajustes no manejo da água podem recuperar a planta rapidamente.
""",

"Formiga cortadeira":"""
O que isso causa: As formigas cortadeiras (gêneros Atta spp. e Acromyrmex spp.) cortam folhas, brotos e outras partes das plantas para cultivar fungos em seus ninhos. Esse comportamento provoca desfolha, redução da fotossíntese, enfraquecimento da planta e diminuição do crescimento, podendo causar prejuízos significativos em mudas e plantas jovens.

O que fazer agora:
    - Inspecionar a área e localizar formigueiros ativos.
    - Proteger mudas e plantas jovens com barreiras físicas, quando necessário.
    - Remover folhas e restos vegetais próximos às plantas atacadas.
    - Manter a área limpa, evitando o acúmulo de material vegetal fresco.

Manejo preventivo:
    - Monitorar regularmente a presença de trilhas e novos formigueiros.
    - Incentivar a presença de inimigos naturais, como aves, tamanduás e lagartos.
    - Utilizar cobertura vegetal e manter o solo em boas condições de manejo.
    - Adotar práticas de Manejo Integrado de Pragas (MIP) para reduzir a ocorrência de infestações.

Atenção: Em infestações grandes ou em lavouras comerciais, o monitoramento constante é essencial. Caso o ataque persista ou cause perdas significativas, recomenda-se buscar orientação técnica local (Embrapa, Emater, extensionistas rurais ou cooperativa agrícola) para avaliar manejo integrado. Evite uso indiscriminado de formicidas químicos para preservar inimigos naturais e saúde do solo.

Observação: O manejo integrado e preventivo é a melhor estratégia a longo prazo. Formigas cortadeiras fazem parte do ecossistema e só viram praga em áreas desequilibradas (monoculturas, solo pobre). Pequenas ações culturais podem reduzir drasticamente os danos sem agredir o ambiente.
""",

"Lagartas":"""
O que isso causa: As lagartas alimentam-se das folhas, brotos e outras partes das plantas, reduzindo a área fotossintética, comprometendo o desenvolvimento da cultura e podendo causar perdas na produtividade quando presentes em altas populações.

O que fazer agora:
    - Inspecionar as plantas regularmente, principalmente no início da manhã ou no final da tarde.
    - Realizar a remoção manual das lagartas, quando a infestação for pequena.
    - Remover folhas severamente danificadas, quando necessário.
    - Monitorar a evolução da infestação para avaliar a necessidade de novas medidas de manejo.

Manejo preventivo:
    - Manter a área limpa, eliminando restos culturais que possam favorecer a permanência da praga.
    - Realizar monitoramento periódico da lavoura.
    - Incentivar a presença de inimigos naturais, como aves e insetos predadores.
    - Adotar práticas de Manejo Integrado de Pragas (MIP), reduzindo o risco de novas infestações.

Atenção: Caso a infestação seja intensa ou os danos persistam, recomenda-se buscar orientação de um técnico para definir a estratégia de controle mais adequada.
""",

"Planta saudável": """
Situação identificada:
A planta apresenta bom desenvolvimento, coloração adequada e não foram identificados sinais visíveis de pragas, doenças ou estresse hídrico durante a análise da imagem.

O que fazer agora:
    - Manter as práticas atuais de manejo da cultura.
    - Realizar inspeções periódicas para identificar precocemente possíveis alterações.
    - Remover folhas secas, danificadas ou com sinais de deterioração.
    - Manter irrigação, adubação e demais tratos culturais de forma equilibrada.

Manejo preventivo:
    - Realizar monitoramento frequente da lavoura.
    - Adotar rotação de culturas, quando aplicável.
    - Utilizar cobertura vegetal para conservação da umidade e proteção do solo.
    - Manter a área limpa e livre de restos vegetais que possam favorecer o surgimento de pragas e doenças.

Observação:
A ausência de sintomas visíveis não elimina a necessidade de monitoramento contínuo. A adoção de boas práticas agrícolas contribui para manter a sanidade da cultura e prevenir o aparecimento de problemas futuros.
""",

"Pulgões": """
O que isso causa: Os pulgões alimentam-se da seiva das plantas, provocando enfraquecimento do desenvolvimento, deformação e enrolamento das folhas, além de favorecerem o surgimento de fumagina devido à excreção de substâncias açucaradas. Em alguns casos, também podem atuar como vetores de doenças causadas por vírus.

O que fazer agora:
    - Inspecionar a planta para identificar a extensão da infestação.
    - Lavar as folhas com água para reduzir a população inicial de pulgões.
    - Remover folhas severamente infestadas, quando necessário.
    - Evitar o excesso de adubação nitrogenada, que favorece a multiplicação da praga.

Manejo preventivo:
    - Incentivar a presença de inimigos naturais, como joaninhas, crisopídeos e sirfídeos.
    - Manter o monitoramento frequente da lavoura para detectar novos focos.
    - Utilizar soluções de baixo impacto ambiental, quando recomendadas por um profissional habilitado.
    - Adotar práticas de Manejo Integrado de Pragas (MIP) para reduzir a ocorrência de infestações.

Atenção: Caso a infestação aumente ou os danos comprometam o desenvolvimento da cultura, recomenda-se procurar orientação de um técnico para definir a estratégia de controle mais adequada.
"""}

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS diagnosticos (
id INTEGER PRIMARY KEY AUTOINCREMENT,
nome_imagem TEXT,
praga TEXT,
confianca REAL,
recomendacao TEXT,
data_analise TEXT
)
""")

conn.commit()

with aba1:

    st.subheader("Envie uma imagem da planta")

    uploaded_file = st.file_uploader(
    "Selecione a imagem",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")
    nome_imagem = uploaded_file.name

    st.image(img, width=400)

    with st.form("analise_form"):
        analisar = st.form_submit_button("Analisar")

        if analisar:

            with st.spinner("Analisando imagem..."):

                img = img.resize((224,224))
                img_array = np.array(img)/255.0
                img_array = np.expand_dims(img_array, axis=0)

                pred = model.predict(img_array)[0]

                idx = np.argmax(pred)

                praga = classes[idx]
                conf = float(pred[idx] * 100)

                recomendacao = recomendacoes.get(praga, "Sem recomendação.")

                if conf < 60:
                    st.warning(
                        "Baixa confiança. A imagem pode não estar clara ou o modelo não tem certeza do diagnóstico."
                    )

                st.success(f"Diagnóstico: {praga}")
                st.write(f"Confiança: {conf:.2f}%")

                st.subheader("Recomendações")
                st.markdown(recomendacao)
           
            cursor.execute("""
            INSERT INTO diagnosticos (nome_imagem, praga, confianca, recomendacao, data_analise)
            VALUES (?, ?, ?, ?, ?)
            """, (
            nome_imagem,
            praga,
            conf,
            recomendacao,
            datetime.now().strftime("%d/%m/%Y %H:%M")
            ))

            conn.commit()

with aba2:

    st.subheader("📋 Histórico de diagnósticos")

    cursor.execute("""
    SELECT *
    FROM diagnosticos
    ORDER BY id DESC
    LIMIT 10
    """)

    rows = cursor.fetchall()

    for row in rows:

        st.markdown("---")

        st.write(f"📅 Data: {row[5]}")
        st.write(f"🌱 Diagnóstico: {row[2]}")
        st.write(f"🎯 Confiança: {row[3]}%")