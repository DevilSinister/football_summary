import json
from pathlib import Path
from main import build_parser, process_video
from pipeline_config import PipelineConfig

for part in (1, 2):
    args = build_parser().parse_args([
        f'input_videos/Sociedad_Atletico_Part_{part}.mp4',
        '--team-a-name', 'Real Sociedad', '--team-a-color', '#dae5f0',
        '--team-b-name', 'Atletico Madrid', '--team-b-color', '#17241a',
        '--no-display', '--clip-dir', f'output_videos/sociedad_test_part_{part}',
    ])
    args.pipeline_config = PipelineConfig.short_clip()
    args.return_pipeline_result = True
    print(f'START PART {part}', flush=True)
    result = process_video(args)
    Path(f'output_videos/sociedad_test_part_{part}.json').write_text(
        json.dumps(result, indent=2, default=str), encoding='utf-8')
    print(f'FINISHED PART {part}', flush=True)
