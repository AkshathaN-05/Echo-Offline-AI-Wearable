# Echo – An Offline AI Wearable for Memory Support

## Overview

Echo is an offline AI-powered wearable designed to support individuals experiencing memory difficulties, including people with Alzheimer's disease.

The system aims to help users recognize familiar faces and interact with their surroundings through voice-based assistance, while prioritizing privacy through offline processing.

## Key Components

- **Face Recognition:** Identifies previously registered individuals.
- **Voice Assistance:** Supports offline speech recognition and text-to-speech.
- **ESP32-Based Wearable:** Handles the embedded hardware functionality.
- **Android Application:** Provides a companion mobile application for the Echo system.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python, C++ |
| Embedded Hardware | ESP32 |
| Face Recognition | OpenCV, face recognition |
| Speech Recognition | Vosk |
| Text-to-Speech | Piper |
| Mobile Application | Android, Kotlin |
| Development Tools | Arduino IDE, VS Code |

## Project Structure

text
Echo-Offline-AI-Wearable/
│
├── main.py
├── .gitignore
├── clear_sd_card_instructions.md
│
└── sketch_apr25a_copy_20260803195718/
    └── sketch_apr25a_copy_20260803195718.ino


## Android Application

The Android application is available as an installable APK.

[Download Echo Android Application – v1.0.0](https://github.com/AkshathaN-05/Echo-Offline-AI-Wearable/releases/tag/v1.0.0)

Download Echo-app.apk from the Assets section of the release.

## Offline Voice Resources

Echo uses:

- Vosk: Offline speech recognition.
- Piper:Offline text-to-speech.

These model and runtime files are not included in this repository because of their size. They must be obtained separately and configured locally before running the corresponding voice functionality.

## Getting Started

1. Clone this repository.
2. Set up the required Python environment.
3. Install the Python dependencies required by the project.
4. Obtain and configure the Vosk and Piper resources.
5. Upload the ESP32 firmware using the appropriate Arduino development environment.
6. Install the Android APK on a compatible Android device.

Refer to the source files and hardware configuration for implementation details.

## Data Privacy

Echo is designed with an emphasis on offline processing and privacy. Local processing helps reduce dependence on cloud-based services.

## Project

Echo – An Offline AI Wearable for Memory Support

Developed as a final-year engineering project.