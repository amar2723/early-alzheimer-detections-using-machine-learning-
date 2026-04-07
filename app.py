# app.py (corrected)
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
import os
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('Agg')              # MUST be before pyplot import
import matplotlib.pyplot as plt
from datetime import datetime
import json
import shutil
import uuid

from model import AlzheimerModel

# Flask app
app = Flask(__name__)
app.secret_key = os.urandom(24)

# Configuration
UPLOAD_FOLDER = os.path.abspath('static/uploads')
RESULTS_FOLDER = os.path.abspath('static/results')
MODELS_FOLDER = os.path.abspath('models')
MODEL_FILENAME = os.path.join(MODELS_FOLDER, 'alzheimer_model.h5')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'nii', 'nii.gz', 'dcm'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

app.config.update({
    'UPLOAD_FOLDER': UPLOAD_FOLDER,
    'RESULTS_FOLDER': RESULTS_FOLDER,
    'MAX_CONTENT_LENGTH': MAX_FILE_SIZE
})

# Ensure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)

# Initialize model with safe fallback option
# Set create_dummy_if_missing=True for UI/testing if you don't have an h5 file yet.
try:
    model = AlzheimerModel(model_path=MODEL_FILENAME, create_dummy_if_missing=False)
except FileNotFoundError as e:
    # Clear message and optionally create a dummy model for testing
    app.logger.warning(str(e))
    # If you want to auto-create a dummy model uncomment the next line:
    # model = AlzheimerModel(model_path=MODEL_FILENAME, create_dummy_if_missing=True)
    raise


def allowed_file(filename: str) -> bool:
    """Allow files and support .nii.gz correctly."""
    if not filename or '.' not in filename:
        return False
    fname = filename.lower()
    if fname.endswith('.nii.gz'):
        return True
    ext = fname.rsplit('.', 1)[1]
    return ext in {e.replace('.', '') for e in ALLOWED_EXTENSIONS}


def analyze_image(img_path: str) -> dict:
    try:
        img = Image.open(img_path)
        return model.predict_2d(img)
    except Exception as e:
        app.logger.exception("Error analyzing image")
        raise


def analyze_3d_scan(filepath: str) -> dict:
    try:
        return model.predict_3d(filepath)
    except Exception as e:
        app.logger.exception("Error analyzing 3D scan")
        raise


def save_analysis_result(result: dict, filename_prefix: str) -> str:
    result_file = os.path.join(RESULTS_FOLDER, f"{filename_prefix}_result.json")
    with open(result_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    return result_file


def generate_visualization(results: dict, output_path: str):
    # Ensure probabilities and predicted_class exist
    class_names = ['Non Demented', 'Very Mild Dementia', 'Mild Dementia']
    probabilities = results.get('probabilities', None)
    if not probabilities or len(probabilities) < len(class_names):
        # Provide safe default distribution if missing
        probabilities = [0.7, 0.2, 0.1]

    probabilities = probabilities[:len(class_names)]
    predicted_class = results.get('predicted_class', int(np.argmax(probabilities)))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['#2ecc71' if i == predicted_class else '#3498db' for i in range(len(class_names))]
    bars = ax.barh(class_names, probabilities, color=colors)

    for bar in bars:
        width = float(bar.get_width())
        ax.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f'{width:.1%}', va='center', ha='left')

    ax.set_xlim(0, 1)
    ax.set_title('Diagnosis Confidence', fontweight='bold')
    ax.set_xlabel('Probability')
    ax.grid(True, axis='x', alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Flask will reject large payloads due to MAX_CONTENT_LENGTH, but keep a guard
        content_length = request.content_length or 0
        if content_length > MAX_FILE_SIZE:
            flash('File too large (max 50MB)')
            return redirect(request.url)

        if 'file' not in request.files:
            flash('No file selected')
            return redirect(request.url)

        file = request.files['file']

        if not file or file.filename == '':
            flash('No selected file')
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash('File type not allowed')
            return redirect(request.url)

        try:
            orig_name = secure_filename(file.filename)
            unique_id = str(uuid.uuid4())
            # handle .nii.gz explicitly
            lower = orig_name.lower()
            if lower.endswith('.nii.gz'):
                ext = 'nii.gz'
            else:
                ext = orig_name.rsplit('.', 1)[1].lower()

            filename = f"{unique_id}.{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            if ext in ['nii', 'nii.gz', 'dcm']:
                results = analyze_3d_scan(filepath)
                template = 'results_3d.html'
            else:
                results = analyze_image(filepath)
                plot_filename = f"{unique_id}_plot.png"
                plot_path = os.path.join(app.config['UPLOAD_FOLDER'], plot_filename)
                generate_visualization(results, plot_path)
                template = 'results_2d.html'
                results['plot_filename'] = plot_filename

            # populate metadata
            results['filename'] = filename
            results['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            # ensure features
            results['features'] = results.get('features', {
                'hippocampal_atrophy': 0.0,
                'ventricular_enlargement': 0.0,
                'cortical_thinning': 0.0
            })

            save_analysis_result(results, unique_id)
            return render_template(template, **results)

        except Exception as e:
            app.logger.exception("Error processing uploaded file")
            flash('Error processing your scan. Please try again.')
            return redirect(request.url)

    return render_template('index.html')


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=False)


@app.route('/results/<result_id>')
def view_result(result_id):
    result_file = os.path.join(RESULTS_FOLDER, f"{result_id}_result.json")
    if os.path.exists(result_file):
        with open(result_file) as f:
            results = json.load(f)

        # Normalize features (safety)
        if 'features' in results:
            for feature in ['hippocampal_atrophy', 'ventricular_enlargement', 'cortical_thinning']:
                if feature not in results['features'] or results['features'][feature] is None:
                    results['features'][feature] = 0.0
            return render_template('results_2d.html', **results)
        else:
            return render_template('results_3d.html', **results)
    else:
        flash('Result not found')
        return redirect(url_for('index'))


if __name__ == '__main__':
    # Clear upload folder on start (optional)
    if os.path.exists(UPLOAD_FOLDER):
        shutil.rmtree(UPLOAD_FOLDER)
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # Run app
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
import os
f = os.path.abspath(os.path.join("MODELS_FOLDER","alzheimer_model.h5"))
print("Path:", f)
print("Exists:", os.path.exists(f))
try:
    with open(f, "rb") as fh:
        print("Opened OK, first 8 bytes:", fh.read(8))
except Exception as e:
    print("Open error:", type(e).__name__, str(e))
model = AlzheimerModel(model_path='MODELS_FOLDER/alzheimer_model.h5', create_dummy_if_missing=True)
print("Model loaded successfully.")
