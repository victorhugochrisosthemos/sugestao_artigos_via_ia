import whisper
import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np
import tempfile
import time
import keyboard
import unicodedata
import string
import pandas as pd
from liqfit.models import T5ForZeroShotClassification
from liqfit.pipeline import ZeroShotClassificationPipeline
from transformers import T5Tokenizer



# Medir o tempo de carregamento do modelo
print("Carregando modelo Whisper Large...")
start_model_time = time.time()
model = whisper.load_model("large")
end_model_time = time.time()
load_duration = end_model_time - start_model_time
print(f"Modelo carregado em {load_duration:.2f} segundos.\n")

start_model_time = time.time()
print("Carregando modelo Liqfit...")
model_local = T5ForZeroShotClassification.from_pretrained("./meu_modelo")
tokenizer_local = T5Tokenizer.from_pretrained("./meu_modelo")
end_model_time = time.time()
load_duration = end_model_time - start_model_time
print(f"Modelo carregado em {load_duration:.2f} segundos.\n")

classifier = ZeroShotClassificationPipeline(
    model=model_local,
    tokenizer=tokenizer_local,
    hypothesis_template="{}",
    encoder_decoder=True
)

# Configuração da gravação
sample_rate = 16000

print("Mantenha a tecla ESPAÇO pressionada para gravar. Quando soltar, o áudio será transcrito.\n(Ctrl+C para sair)\n")

try:
    while True:
        print("\n##################################################\n")
        print("Ao pressionar e manter espaço irá gravar...")

        # Espera o pressionamento da tecla
        keyboard.wait("space")
        print("Gravando... (mantenha pressionado)")

        frames = []

        # Enquanto a tecla espaço estiver pressionada, capture áudio
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype='int16') as stream:
            while keyboard.is_pressed("space"):
                data, _ = stream.read(1024)
                frames.append(data)

        print("Tecla solta! Parando gravação e transcrevendo...")

        # Concatena todos os frames em um array numpy
        audio_data = np.concatenate(frames, axis=0)

        # Salva o áudio temporariamente
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
            wav.write(temp_audio.name, sample_rate, audio_data)
            audio_path = temp_audio.name

        # Transcreve com Whisper
        start_time = time.time()
        result = model.transcribe(audio_path, language='pt')
        duration_proc = time.time() - start_time

        texto = result["text"]

        print("\nTRANSCRIÇÃO:")
        print(texto)
        print(f"Tempo de processamento: {duration_proc:.2f} segundos\n")

        sequence_to_classify = texto

        dicionario = {}
        chave_atual = None
        buffer = []

        with open("teste_doc2.txt", "r", encoding="utf-8") as txt_file:
            for linha in txt_file:
                linha = linha.rstrip()

                if linha.startswith("#####"):  # nova chave
                    if chave_atual and buffer:
                        dicionario[chave_atual] = f"{chave_atual}\n" + "\n".join(buffer).strip()
                        buffer = []
                    chave_atual = linha.replace("#####", "").strip()

                elif linha.startswith("-" * 10):  # separador
                    if chave_atual and buffer:
                        dicionario[chave_atual] = f"{chave_atual}\n" + "\n".join(buffer).strip()
                        chave_atual = None
                        buffer = []

                elif chave_atual:  # conteúdo
                    buffer.append(linha)

        if chave_atual and buffer:
            dicionario[chave_atual] = f"{chave_atual}\n" + "\n".join(buffer).strip()

        # ----------------------------
        # Classificação usando as chaves do dicionário
        # ----------------------------
        candidate_labels = list(dicionario.keys())  # o classificador espera uma lista, não um dicionário

        result = classifier(sequence_to_classify, candidate_labels, multi_label=False)

        print("\n---------------------------------------------------\n")

        print("Resultado da classificação offline:")
        print(result)

        print("\n---------------------------------------------------\n\n")


        # ----------------------------
        # Pegar os dois melhores resultados
        # ----------------------------
        top_labels = result["labels"][:2]  # primeiros dois labels
        top_scores = result["scores"][:2]  # primeiros dois scores

        print("\nAs 2 categorias mais mais prováveis são:\n")
        for label, score in zip(top_labels, top_scores):
            print(f"Categoria: {label} (score: {score:.4f})")
            if label in dicionario:
                True
                #print("Conteúdo associado:\n")
                #print(dicionario[label])
                #print("-" * 40)


except KeyboardInterrupt:
    print("\nEncerrado pelo usuário.")
except Exception as e:
    print(f"Erro: {e}")
