"""Análise de mídia local com metadados, transcrição e detecção opcionais."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile


def probe(path):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(path)],
        capture_output=True, text=True, check=True, timeout=30)
    data = json.loads(result.stdout)
    fmt = data.get('format', {})
    streams = data.get('streams', [])
    return {'duration': float(fmt.get('duration', 0)), 'format': fmt.get('format_name'),
            'streams': [{'type': s.get('codec_type'), 'codec': s.get('codec_name'),
                         'width': s.get('width'), 'height': s.get('height')} for s in streams]}


def analyze(path, *, whisper_model=None, yolo_weights=None, interval=2.0, probe_fn=probe,
            transcribe_fn=None, detect_fn=None):
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError('Intervalo deve ser positivo e finito.')
    path = Path(path)
    if not path.is_file():
        raise ValueError('Arquivo de mídia inexistente.')
    metadata = probe_fn(path)
    report = {'source': path.name, 'metadata': metadata,
              'transcription': {'status': 'not_requested', 'segments': []},
              'objects': {'status': 'not_requested', 'detections': []}}
    types = {s.get('type') for s in metadata['streams']}
    if whisper_model:
        if 'audio' not in types:
            report['transcription']['status'] = 'no_audio'
        else:
            transcribe_fn = transcribe_fn or transcribe
            report['transcription'] = {'status': 'completed', 'segments': transcribe_fn(path, whisper_model)}
    if yolo_weights:
        if 'video' not in types:
            report['objects']['status'] = 'no_video'
        else:
            detect_fn = detect_fn or detect
            report['objects'] = {'status': 'completed', 'detections': detect_fn(path, yolo_weights, interval)}
    return report


def transcribe(path, model_path):
    from faster_whisper import WhisperModel
    if not Path(model_path).is_dir():
        raise ValueError('Informe o diretório local de um modelo Whisper.')
    model = WhisperModel(str(model_path), device='cpu', compute_type='int8', local_files_only=True)
    segments, _ = model.transcribe(str(path), vad_filter=True)
    return [{'start': round(s.start, 3), 'end': round(s.end, 3), 'text': s.text.strip()} for s in segments]


def detect(path, weights, interval):
    from ultralytics import YOLO
    if not Path(weights).is_file():
        raise ValueError('Informe um arquivo local de pesos YOLO.')
    model = YOLO(str(weights))
    results = []
    # Extrai frames em frequência fixa, limitando a resolução para execução local.
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vf',
                        f'fps=1/{interval}:start_time=0,scale=640:-2',
                        str(Path(tmp) / 'frame-%06d.jpg')], check=True, timeout=300)
        for idx, frame in enumerate(sorted(Path(tmp).glob('frame-*.jpg'))):
            for result in model.predict(str(frame), device='cpu', verbose=False, conf=0.35):
                for box in result.boxes:
                    cls = int(box.cls.item())
                    results.append({'timestamp': round(idx * interval, 3),
                                    'label': result.names[cls],
                                    'confidence': round(float(box.conf.item()), 4),
                                    'bbox_xyxy': [round(float(v), 1) for v in box.xyxy[0].tolist()]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('report.json'))
    parser.add_argument('--whisper-model')
    parser.add_argument('--yolo-weights')
    parser.add_argument('--interval', type=float, default=2.0)
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError('O relatório não pode sobrescrever a mídia.')
        report = analyze(args.input, whisper_model=args.whisper_model,
                         yolo_weights=args.yolo_weights, interval=args.interval)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Relatório gerado: {args.output}')
    except (ValueError, OSError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f'Erro: {error}\n')


if __name__ == '__main__':
    main()
