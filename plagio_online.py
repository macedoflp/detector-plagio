import requests
import nltk
from serpapi import GoogleSearch
from sentence_transformers import SentenceTransformer, util
from bs4 import BeautifulSoup
from docx import Document
import time

nltk.download("punkt")


SERP_API_KEY = "sua_chave"
NUM_RESULTS = 3
SIMILARIDADE_MINIMA = 0.78
CHUNK_MINIMO = 800  

modelo = SentenceTransformer("all-MiniLM-L6-v2")



def ler_docx(caminho):
    doc = Document(caminho)
    paragrafos = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragrafos)



def criar_chunks(texto, minimo=CHUNK_MINIMO):
    sentencas = nltk.sent_tokenize(texto)
    chunks = []
    atual = ""

    for s in sentencas:
        if len(atual) + len(s) < minimo:
            atual += " " + s
        else:
            chunks.append(atual.strip())
            atual = s


    if atual.strip():
        chunks.append(atual.strip())


    if len(chunks) > 30:
        tamanho_final = len(texto) // 30
        chunks = [
            texto[i:i+tamanho_final]
            for i in range(0, len(texto), tamanho_final)
        ]

    return chunks


def buscar_google(query):
    try:
        params = {
            "engine": "google",
            "api_key": SERP_API_KEY,
            "q": query,
            "num": NUM_RESULTS,
        }
        search = GoogleSearch(params)
        results = search.get_dict()
        return results.get("organic_results", [])
    except Exception:
        return []


def baixar_pagina(url):
    try:
        html = requests.get(url, timeout=10).text
        sopa = BeautifulSoup(html, "html.parser")
        return sopa.get_text(separator=" ", strip=True)
    except:
        return ""



def detectar_plagio(texto):
    chunks = criar_chunks(texto)
    emb_chunks = modelo.encode(chunks, convert_to_tensor=True)

    resultados = []

    print(f"\n🔍 Iniciando verificação com {len(chunks)} trechos grandes...\n")

    for i, trecho in enumerate(chunks):
        print(f"🔎 Busca ({i+1}/{len(chunks)})...")

        busca = buscar_google(f'"{trecho[:120]}"')  # evita gastar cota com frases longas
        time.sleep(0.6)

        for item in busca:
            url = item.get("link")
            if not url:
                continue

            conteudo = baixar_pagina(url)
            if not conteudo:
                continue

            sent_web = nltk.sent_tokenize(conteudo)
            if not sent_web:
                continue

            emb_web = modelo.encode(sent_web, convert_to_tensor=True)
            sim_scores = util.cos_sim(emb_chunks[i], emb_web)

            max_sim = float(sim_scores.max())
            idx_max = int(sim_scores.argmax())

            if max_sim >= SIMILARIDADE_MINIMA:
                resultados.append({
                    "trecho": trecho,
                    "sentenca_web": sent_web[idx_max],
                    "url": url,
                    "similaridade": max_sim
                })

    return resultados



if __name__ == "__main__":
    arquivo = "seuarquivo.docx"
    texto = ler_docx(arquivo)

    print("Lendo arquivo...")
    encontrados = detectar_plagio(texto)

    print("\n===== RESULTADOS =====\n")

    if not encontrados:
        print("🎉 Nenhum plágio foi detectado.")
    else:
        for r in encontrados:
            print("⚠️ POSSÍVEL PLÁGIO:\n")
            print(f"• Trecho do TCC: {r['trecho']}\n")
            print(f"• Texto encontrado: {r['sentenca_web']}\n")
            print(f"• Similaridade: {r['similaridade']:.2f}")
            print(f"• Fonte: {r['url']}")
            print("-" * 100)
