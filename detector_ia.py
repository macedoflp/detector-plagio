import nltk
import torch
import math
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from docx import Document
from nltk.tokenize import sent_tokenize

nltk.download("punkt")


tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()

def calcular_perplexidade(texto):
    inputs = tokenizer(texto, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        output = model(**inputs, labels=inputs["input_ids"])
    
    loss = output.loss.item()
    perplexidade = math.exp(loss)
    return perplexidade


def ler_docx(caminho):
    doc = Document(caminho)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def ler_arquivo(caminho):
    if caminho.endswith(".docx"):
        return ler_docx(caminho)
    if caminho.endswith(".txt"):
        return open(caminho, "r", encoding="utf8").read()
    raise ValueError("Use apenas .docx ou .txt.")



def criar_blocos(texto, tamanho_bloco=800):
    sentencas = sent_tokenize(texto)
    blocos = []
    atual = ""

    for s in sentencas:
        if len(atual) + len(s) < tamanho_bloco:
            atual += " " + s
        else:
            blocos.append(atual.strip())
            atual = s

    if atual.strip():
        blocos.append(atual.strip())

    return blocos


def analisar_blocos(blocos):
    resultados = []

    for bloco in blocos:
        ppl = calcular_perplexidade(bloco)

        palavras = bloco.split()
        tamanhos = [len(p) for p in palavras]
        if len(tamanhos) > 1:
            media = sum(tamanhos) / len(tamanhos)
            variancia = sum((x - media) ** 2 for x in tamanhos) / (len(tamanhos) - 1)
        else:
            variancia = 0

        resultados.append({
            "texto": bloco,
            "perplexidade": ppl,
            "burstiness": variancia
        })

    return resultados



def classificar(bloco, limiar_ia=3):
    ppl = bloco["perplexidade"]
    burst = bloco["burstiness"]

    score = 0


    if ppl < 35:
        score += 2
    elif ppl < 55:
        score += 1


    if burst < 6:
        score += 2
    elif burst < 10:
        score += 1

    return "Suspeito (Possível IA)" if score >= limiar_ia else "Humano"


if __name__ == "__main__":
    arquivo = "seuarquivo.docx"
    texto = ler_arquivo(arquivo)

    TAMANHO_BLOCO = 850     
    LIMIAR_IA = 4

    print("\n🔍 Analisando possíveis trechos gerados por IA...\n")

    blocos = criar_blocos(texto, TAMANHO_BLOCO)
    analises = analisar_blocos(blocos)

    suspeitos = [
        a for a in analises
        if classificar(a, LIMIAR_IA) == "Suspeito (Possível IA)"
    ]

    if not suspeitos:
        print("🎉 Nenhum trecho suspeito encontrado.")
    else:
        print(f"⚠️ {len(suspeitos)} trechos suspeitos encontrados:\n")
        for s in suspeitos:
            print("-" * 100)
            print("Trecho suspeito:\n", s["texto"])
            print("\nPerplexidade:", round(s["perplexidade"], 2))
            print("Burstiness:", round(s["burstiness"], 2))
            print("Classificação: Suspeito")
            print("-" * 100)
