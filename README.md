# AI Video Analytics Lab

Laboratório independente de análise de mídia: metadados, transcrição e detecção de objetos, com saída JSON rastreável.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![FFmpeg](https://img.shields.io/badge/FFmpeg-media-009639) [![CI](https://github.com/eniohenrique/ai-video-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/eniohenrique/ai-video-analytics/actions/workflows/ci.yml)


## Demonstração online | Live demo

[**Acessar demonstração interativa**](https://enio-henrique-portfolio.enio-henrique12.chatgpt.site/demo.html?project=video) · [Portfólio profissional](https://enio-henrique-portfolio.enio-henrique12.chatgpt.site)

A demo utiliza um vídeo sintético real e permite selecionar mídia local, extrair duração e dimensões e baixar um relatório JSON. O arquivo não é enviado a servidores. Whisper e YOLO não são executados no navegador; a inferência continua opcional no CLI original.

![Screenshot real da demonstração web](docs/demo.jpg)

### Arquitetura da versão web

```mermaid
flowchart LR
 A[Vídeo sintético ou arquivo local] --> B[HTMLVideoElement]
 B --> C[Metadados reais do navegador]
 C --> D[Relatório JSON]
 D --> E[Download local]
 C --> F[Status de engines não solicitados]
```

A arquitetura original do laboratório está documentada abaixo.

## Arquitetura
```mermaid
flowchart LR
    A[Arquivo local] --> B[FFprobe]
    B --> C{Engines opcionais}
    C --> D[Whisper: transcrição]
    C --> E[FFmpeg + YOLO: objetos]
    B --> F[Relatório JSON]
    D --> F
    E --> F
```

## Execução sem modelos
Instale Python 3.12, FFmpeg e FFprobe. O modo de metadados não precisa de bibliotecas Python extras.
```bash
ffmpeg -f lavfi -i color=c=blue:s=160x120:r=10 -t 1 -c:v mpeg4 sample.mp4
python analyze.py sample.mp4 --output report.json
python -m unittest -v
```
O relatório contém duração, codecs, dimensões, status dos engines e listas de resultados. Quando um modelo não é solicitado, o status é `not_requested`; não são inventadas inferências.

## Inferência opcional
```bash
python -m pip install -r requirements-ai.txt
python analyze.py video.mp4 --whisper-model /caminho/modelo-whisper --yolo-weights /caminho/pesos.pt --interval 2
```
Forneça modelos locais de fontes confiáveis, compatíveis com faster-whisper e Ultralytics. A transcrição usa CPU/int8; objetos são detectados em frames amostrados, com confiança e bounding box no frame redimensionado. Os tempos das detecções são aproximados. Considere licenças dos modelos e dependências para seu uso.

## Validação e limitações
Quatro testes locais passaram em Python 3.12, incluindo FFmpeg real para gerar mídia sintética. O pipeline opcional foi testado com adaptadores simulados; os pesos não foram instalados e a qualidade da inferência ainda não foi validada. Processe apenas mídias autorizadas. Esta versão é um CLI local, não um serviço de produção para arquivos não confiáveis ou longos.

## English
Independent local video analysis lab with FFprobe metadata, optional local Whisper transcription and YOLO object detection, and structured JSON reports. No corporate assets or client data.
