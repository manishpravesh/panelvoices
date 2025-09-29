import os
import json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from moviepy.editor import VideoFileClip
from pydub import AudioSegment
from pydub.silence import split_on_silence, detect_nonsilent

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'output' 
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_FOLDER, 'segmented_clips'), exist_ok=True)

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "http://localhost:3000"}})

def process_video_file(video_path, base_output_path):
    output_audio_path = os.path.join(base_output_path, "extracted_audio.wav")
    timestamps_file_path = os.path.join(base_output_path, "speech_timestamps.json")
    segments_folder_path = os.path.join(base_output_path, "segmented_clips")

    video_clip = VideoFileClip(video_path)
    audio_clip = video_clip.audio
    audio_clip.write_audiofile(output_audio_path, fps=16000, nbytes=2, codec='pcm_s16le')
    audio_clip.close()
    video_clip.close()
    audio = AudioSegment.from_wav(output_audio_path).set_channels(1)

    nonsilent_ranges = detect_nonsilent(audio, min_silence_len=500, silence_thresh=-40)
    timestamps = [{"start": start/1000.0, "end": end/1000.0} for start, end in nonsilent_ranges]
    with open(timestamps_file_path, 'w') as f:
        json.dump(timestamps, f, indent=2)

    speech_chunks = split_on_silence(audio, min_silence_len=500, silence_thresh=-40, keep_silence=200)
    segment_paths = []
    for i, chunk in enumerate(speech_chunks):
        segment_file_name = f"segment_{i+1:02d}.wav"
        segment_path = os.path.join(segments_folder_path, segment_file_name)
        chunk.export(segment_path, format="wav")
        segment_paths.append(os.path.join('segmented_clips', segment_file_name))

    return {
        "extracted_audio": "extracted_audio.wav",
        "timestamps_file": "speech_timestamps.json",
        "segments": segment_paths
    }

@app.route('/process-video', methods=['POST'])
def process_video_endpoint():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        filename = secure_filename(file.filename)
        video_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(video_path)
        try:
            results = process_video_file(video_path, OUTPUT_FOLDER)
            return jsonify(results)
        except Exception as e:
            return jsonify({"error": f"An error occurred: {str(e)}"}), 500

@app.route('/output/<path:folder>/<path:filename>')
def serve_segmented_file(folder, filename):
    return send_from_directory(os.path.join(OUTPUT_FOLDER, folder), filename)

@app.route('/output/<path:filename>')
def serve_output_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)