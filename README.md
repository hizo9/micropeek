<div align="center">

<img height="120" src="https://i.imgur.com/80pBPAY.png" />

# Micropeek

[![GitHub License](https://img.shields.io/github/license/hizo9/micropeek)](https://github.com/hizo9/micropeek/blob/main/LICENSE)
[![GitHub Top Language](https://img.shields.io/github/languages/top/hizo9/micropeek)](https://github.com/hizo9/micropeek)

</div>

Intelligence-Driven Microscopy & Specimen Analysis — a Gradio-powered tool that uses YOLOv8 object detection and Groq LLM inference to identify and explain microorganisms on microscope slides.

## Installation

```bash
git clone https://github.com/hizo9/micropeek.git
cd micropeek
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Upload a microscope slide image through the Gradio interface, adjust the detection sensitivity threshold, and click **RUN ANALYSIS**. The detected specimens populate the chat panel for follow-up questions. Optionally generate a PDF transcript of the session.

## Preview

![screenshot](https://i.imgur.com/12ePeqG.png)
