// Echo - An Offline AI Wearable for Memory Support
// ESP32-S3 AI Camera (DFRobot)
// Phase 2 - SD card + speaker + onboard microphone wired. Buttons NOT yet connected.
//
// Recognition is triggered by the ESP32's ONBOARD microphone (voice: "who
// is this") OR by keyboard R + Enter on the laptop. Laptop microphone is
// no longer used for triggering.
//
// PHONE MIGRATION (this build): all processing that ran on the laptop
// (main.py) now runs in the Echo Android app. The phone joins this board's
// own access point (ECHO_CARETAKER / 192.168.4.1) and uses the SAME HTTP
// endpoints the laptop used. Additions only — nothing existing was removed:
//   GET  /faceDatabaseMobile        -> sends /face_db_mobile.json
//   POST /uploadFaceDatabaseMobile  -> stores /face_db_mobile.json
//   GET  /knownFacesList            -> lists /known_faces/*.jpg (one per line)
//   GET  /knownFaceFile?name=X.jpg  -> sends one file from /known_faces
// The phone uses a different face model than dlib, so its face data lives
// in its own file; /face_encodings.pkl is left untouched for the laptop.
// /knownFacesList + /knownFaceFile let the phone rebuild its face data from
// the photos already stored in /known_faces (no re-enrollment needed).
//
// FIX 1 (this build): Capture Person was showing the PREVIOUS photo
// instead of a fresh one. Root cause: getStableFrame(0) grabbed whatever
// frame was already sitting in the single camera buffer, not a newly
// captured one. Fixed by discarding a couple of frames first, same as
// the recognition path already did.
//
// FIX 2 (this build): Onboard microphone re-enabled with a hard-deadline
// recording loop (never blocks indefinitely — this is what caused the
// earlier board crash) and a digital gain boost so speech is picked up
// from further away. Gain is tunable — see MIC_GAIN below.
//
// FIX 3 (this build): camera_config_t was left uninitialized (only some
// fields were set), so unset fields such as fb_location held garbage
// stack values. Combined with PSRAM being disabled in the Tools menu,
// this caused cam_dma_config() to fail to allocate the frame buffer at
// boot ("frame buffer malloc failed"). Fixed by zero-initializing the
// struct and explicitly setting fb_location based on psramFound().
// NOTE: You must also set Tools > PSRAM > "OPI PSRAM" in the Arduino IDE
// for this board — this code fix alone will not help if PSRAM stays
// disabled in the board menu, since psramFound() will simply return false
// and the camera will fall back to DRAM (which is too small for VGA JPEG
// frames on most of these boards).

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include "FS.h"
#include "SD.h"
#include "SPI.h"
#include "ESP_I2S.h"
#include <WiFiClient.h>


#define SD_CARD_CS 10
#define BUTTON_GPIO 44
#define BUTTON_DEBOUNCE_MS 50
#define RECOGNITION_DIR "/recognition"

String currentRecognitionFile = "";
const char* AP_SSID = "ECHO_CARETAKER";
const char* AP_PASS = "12345678";


WebServer server(80);


// ============================================================
// AUDIO
// ============================================================

#define SAMPLE_RATE 16000
// NOTE: This must stay 16000 — the Vosk speech model on the laptop is
// trained specifically for 16kHz audio. Raising this would break speech
// recognition entirely, not improve pickup distance. Use MIC_GAIN below
// to improve distance pickup instead.


// ============================================================
// SPEAKER
// ============================================================

#define I2S_BCLK 45
#define I2S_LRCK 46
#define I2S_DOUT 42


I2SClass speakerI2S;


// ============================================================
// MICROPHONE — re-enabled, onboard PDM mic
// ============================================================

#define MIC_PDM_CLK 38
#define MIC_PDM_DATA 39

// Digital gain applied to captured mic samples before sending to the
// laptop for speech recognition. Higher = picks up quieter/farther
// speech, but also amplifies background noise (which can cause the
// speech recognizer to "hear" false words). Tune this value based on
// real testing in your actual room:
//   - Too many missed triggers from a distance -> increase slightly
//   - False triggers / random words detected -> decrease
#define MIC_GAIN 5.0f

I2SClass micI2S;


// ============================================================
// STATE VARIABLES
// ============================================================

bool metaSaved = false;
bool enrollRequested = false;
bool buttonEvent = false;
bool lastButtonReading = HIGH;
bool stableButtonState = HIGH;
unsigned long lastButtonChangeTime = 0;

String savedName = "";
String savedRelationship = "";
String savedContext = "";

bool pendingApproval = false;
bool pendingUploadSuccess = false;

File pendingUploadFile;

bool sdReady = false;
bool speechReady = false;

uint8_t *latestCapture = nullptr;
size_t latestCaptureLen = 0;
// ============================================================
// CAMERA PIN DEFINITIONS
// ============================================================

#define PWDN_GPIO_NUM    -1
#define RESET_GPIO_NUM   -1

#define XCLK_GPIO_NUM     5

#define Y9_GPIO_NUM       4
#define Y8_GPIO_NUM       6
#define Y7_GPIO_NUM       7
#define Y6_GPIO_NUM       14
#define Y5_GPIO_NUM       17
#define Y4_GPIO_NUM       21
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM       16

#define VSYNC_GPIO_NUM    1
#define HREF_GPIO_NUM     2
#define PCLK_GPIO_NUM     15

#define SIOD_GPIO_NUM     8
#define SIOC_GPIO_NUM     9


// ============================================================
// FORWARD DECLARATIONS
// ============================================================

camera_fb_t* getStableFrame(int discardCount);

void saveCaptureToSD(camera_fb_t* fb);

void tuneCamera();

void initAudio();

void initMicrophone();

void playWavFromSD();

void handleRoot();

void handleCaptureImage();

void handleCaptureEnroll();

void handleRecognitionCapture();

void handleFrameJpg();

void handleSaveInfo();

void handleMeta();

void handleClearMeta();

void handlePendingImage();

void handlePendingStatus();

void handleClearPending();

void handleUploadSpeech();

void handleUploadPending();

void handleUploadPendingDone();

void handleRecordAudio();

void setupWiFiServer();

bool initSDCard();

// ============================================================
// ECHO PERMANENT FACE DATABASE + LOG STORAGE
// ============================================================

#define KNOWN_FACES_DIR "/known_faces"
#define FACE_DATABASE_FILE "/face_encodings.pkl"
#define LOGS_DIR "/logs"

File faceDatabaseUploadFile;

bool faceDatabaseUploadSuccess = false;

bool ensureKnownFacesDirectory();
bool ensureLogsDirectory();

String sanitizeFilePart(String value);
String jsonEscape(String value);

bool saveKnownPersonToSD(
    String name,
    String relationship,
    String context
);

bool savePendingPersonToSD(
    String name,
    String relationship,
    String context
);

void handleFaceDatabase();
void handleUploadFaceDatabase();
void handleSaveKnownPerson();
void handleSavePendingPerson();
void handleRecognitionLog();

// ============================================================
// PHONE (ANDROID) FACE DATABASE + KNOWN FACES ACCESS
// ============================================================

#define MOBILE_FACE_DATABASE_FILE "/face_db_mobile.json"
#define MOBILE_FACE_DATABASE_TEMP "/face_db_mobile.tmp"

File mobileDatabaseUploadFile;

bool mobileDatabaseUploadSuccess = false;

void handleMobileFaceDatabase();
void handleUploadMobileFaceDatabase();
void handleUploadMobileFaceDatabaseDone();
void handleKnownFacesList();
void handleKnownFaceFile();
// ============================================================
// SERIAL LOGGING
// ============================================================

void logMsg(const char* tag, const String &msg)
{
    Serial.print("[ECHO][");
    Serial.print(tag);
    Serial.print("] ");
    Serial.println(msg);
}


// ============================================================
// CARETAKER PORTAL HTML  (unchanged from your working version)
// ============================================================

String htmlPage()
{
return R"rawliteral(

<!DOCTYPE html>

<html>

<head>

<meta charset="UTF-8">

<meta
name="viewport"
content="width=device-width, initial-scale=1"
>

<title>Echo Caretaker Portal</title>


<style>

body{
font-family:Arial,Helvetica,sans-serif;
background:#edf2f7;
margin:0;
padding:20px;
display:flex;
justify-content:center;
align-items:center;
min-height:100vh;
}


.card{
width:90%;
max-width:480px;
background:white;
padding:0 0 28px 0;
border-radius:20px;
box-shadow:0 8px 30px rgba(0,0,0,0.08);
overflow:hidden;
}


.header{
text-align:center;
padding:28px 28px 0 28px;
}


.header h2{
margin:0;
font-size:26px;
color:#1565c0;
}


.header p{
margin-top:8px;
font-size:14px;
color:#666;
}


.badge{
display:inline-block;
padding:6px 12px;
background:#e8f5e9;
color:#2e7d32;
font-size:13px;
border-radius:20px;
margin-top:10px;
font-weight:600;
}


/* ===== TABS ===== */

.tabs{
display:flex;
margin-top:22px;
border-bottom:1px solid #e2e8f0;
}


.tab-btn{
flex:1;
padding:14px 8px;
background:none;
border:none;
border-bottom:3px solid transparent;
font-size:15px;
font-weight:600;
color:#94a3b8;
cursor:pointer;
transition:0.2s;
position:relative;
}


.tab-btn.active{
color:#1565c0;
border-bottom-color:#1565c0;
}


.notif-dot{
display:inline-block;
min-width:18px;
height:18px;
padding:0 5px;
background:#e53935;
color:white;
font-size:11px;
font-weight:700;
border-radius:10px;
margin-left:6px;
vertical-align:middle;
line-height:18px;
}


.tab-panel{
display:none;
padding:24px 28px 0 28px;
}


.tab-panel.active{
display:block;
}


.section h3{
margin:0 0 10px 0;
color:#1565c0;
}


.preview{
width:100%;
margin-top:20px;
border-radius:14px;
border:1px solid #ddd;
display:block;
min-height:2px;
}


label{
display:block;
margin-top:18px;
font-size:14px;
font-weight:600;
color:#333;
}


input,
textarea{
width:100%;
padding:14px;
margin-top:6px;
border:1px solid #d1d5db;
border-radius:12px;
font-size:15px;
box-sizing:border-box;
outline:none;
}


button.primary{
width:100%;
padding:15px;
margin-top:18px;
background:#1565c0;
border:none;
border-radius:12px;
font-size:16px;
font-weight:bold;
color:white;
cursor:pointer;
}


button.primary:hover{
background:#0d47a1;
}


button.primary:disabled{
background:#9ca3af;
cursor:not-allowed;
}


.pending-empty{
text-align:center;
padding:40px 10px;
color:#94a3b8;
font-size:14px;
}


.pending-box{
background:#fff8e1;
border:1px solid #ffe082;
padding:15px;
border-radius:12px;
margin-top:15px;
}


#pendingContent{
display:none;
}


#status{
margin-top:16px;
text-align:center;
font-weight:600;
color:#2e7d32;
}


.info{
margin-top:20px;
padding:12px;
background:#f8fafc;
border-radius:12px;
font-size:13px;
line-height:1.5;
color:#666;
}

</style>

</head>


<body>


<div class="card">


<div class="header">

<h2>Echo Caretaker Portal</h2>

<p>Add familiar people into Echo memory</p>

<div class="badge">
SD Storage Active
</div>

</div>


<!-- ================================================= -->
<!-- TABS -->
<!-- ================================================= -->

<div class="tabs">

<button
class="tab-btn active"
id="tabBtnAdd"
onclick="switchTab('add')"
>
Add Person
</button>

<button
class="tab-btn"
id="tabBtnPending"
onclick="switchTab('pending')"
>
Pending
<span
id="pendingBadge"
class="notif-dot"
style="display:none;"
>1</span>
</button>

</div>


<!-- ================================================= -->
<!-- TAB: ADD PERSON -->
<!-- ================================================= -->

<div
id="tabPanelAdd"
class="tab-panel active"
>

<div class="section">

<button
class="primary"
id="captureBtn"
onclick="captureFace()"
>
Capture Person
</button>


<img
id="preview"
class="preview"
style="display:none;"
alt="Captured person"
>


<label>
Name
</label>


<input
id="name"
placeholder="Example : Thrisha"
>


<label>
Relationship
</label>


<input
id="relationship"
placeholder="Example : Friend"
>


<label>
Context
</label>


<textarea
id="context"
rows="4"
placeholder="Example : She likes music and works with me"
></textarea>


<button
class="primary"
onclick="saveInfo()"
>
Save to Echo
</button>


</div>


<div class="info">

Tap "Capture Person" to take a fresh photo, then
fill in their details and save.

</div>

</div>


<!-- ================================================= -->
<!-- TAB: PENDING -->
<!-- ================================================= -->

<div
id="tabPanelPending"
class="tab-panel"
>

<div
id="pendingEmpty"
class="pending-empty"
>
No pending person right now.
<br><br>
When Echo can't identify someone, they'll
appear here automatically.
</div>


<div id="pendingContent">

<div class="pending-box">

<p>
Echo could not identify this person.
</p>


<img
id="pendingPreview"
class="preview"
src=""
alt="Pending person"
>


</div>


<label>
Name
</label>


<input
id="pendingName"
placeholder="Example : Akshatha"
>


<label>
Relationship
</label>


<input
id="pendingRelationship"
placeholder="Example : Friend"
>


<label>
Context
</label>


<textarea
id="pendingContext"
rows="4"
placeholder="Example : She works with me"
></textarea>


<button
class="primary"
id="savePendingButton"
onclick="savePending()"
>
Save Person to Echo
</button>

</div>

</div>


<div style="padding:0 28px;">
<p id="status"></p>
</div>


</div>


<script>


// ============================================================
// TABS
// ============================================================

function switchTab(name)
{
    const addBtn = document.getElementById('tabBtnAdd');
    const pendingBtn = document.getElementById('tabBtnPending');
    const addPanel = document.getElementById('tabPanelAdd');
    const pendingPanel = document.getElementById('tabPanelPending');

    if(name === 'pending')
    {
        addBtn.classList.remove('active');
        pendingBtn.classList.add('active');
        addPanel.classList.remove('active');
        pendingPanel.classList.add('active');
    }
    else
    {
        pendingBtn.classList.remove('active');
        addBtn.classList.add('active');
        pendingPanel.classList.remove('active');
        addPanel.classList.add('active');
    }
}


// ============================================================
// PENDING PERSON — badge notification + polling
// ============================================================

let pendingCheckRunning = false;


function checkPending()
{

    if(pendingCheckRunning)
    {
        return;
    }


    pendingCheckRunning = true;


    fetch(
        "/pendingStatus?" + Date.now(),
        {
            cache: "no-store"
        }
    )

    .then(response =>
    {

        if(!response.ok)
        {
            throw new Error(
                "Pending status request failed"
            );
        }

        return response.text();

    })

    .then(data =>
    {

        data = data.trim();

        const badge = document.getElementById('pendingBadge');
        const empty = document.getElementById('pendingEmpty');
        const content = document.getElementById('pendingContent');
        const pendingPreview = document.getElementById('pendingPreview');

        if(data === "YES")
        {

            badge.style.display = 'inline-block';
            empty.style.display = 'none';
            content.style.display = 'block';

            pendingPreview.src =
                "/pending.jpg?" +
                Date.now();

        }

        else
        {

            badge.style.display = 'none';
            empty.style.display = 'block';
            content.style.display = 'none';

        }

    })

    .catch(error =>
    {

        console.log(
            "Pending check error:",
            error
        );

    })

    .finally(() =>
    {

        pendingCheckRunning = false;

    });

}


checkPending();


setInterval(
    checkPending,
    2000
);


// ============================================================
// CAPTURE PERSON — reliable, no stale-image confusion
// ============================================================

function captureFace()
{

    const btn = document.getElementById('captureBtn');
    const preview = document.getElementById('preview');
    const status = document.getElementById('status');

    btn.disabled = true;
    btn.innerHTML = "Capturing...";

    preview.style.display = 'none';
    preview.src = '';

    status.innerHTML = "Capturing person...";


    fetch(
        "/captureEnroll"
    )

    .then(response =>
    {

        return response.text();

    })

    .then(data =>
    {

        if(data.trim() === "OK")
        {

            preview.onload = function()
            {
                preview.style.display = 'block';
            };

            preview.src =
                "/capture.jpg?" +
                Date.now();

            status.innerHTML =
                "Photo Captured";

        }

        else
        {

            status.innerHTML =
                "Capture Failed";

        }

    })

    .catch(error =>
    {

        console.log(
            "Capture error:",
            error
        );

        status.innerHTML =
            "Camera Error";

    })

    .finally(() =>
    {

        btn.disabled = false;
        btn.innerHTML = "Capture Person";

    });

}


// ============================================================
// NORMAL SAVE
// ============================================================

function saveInfo()
{

    let name =
        document.getElementById(
            "name"
        ).value.trim();


    let relationship =
        document.getElementById(
            "relationship"
        ).value.trim();


    let context =
        document.getElementById(
            "context"
        ).value.trim();


    if(!name || !relationship)
    {

        document.getElementById(
            "status"
        ).innerHTML =
            "Please enter name and relationship";


        return;

    }


    document.getElementById(
        "status"
    ).innerHTML =
        "Saving person...";


    fetch(
        "/saveinfo?name=" +
        encodeURIComponent(name) +

        "&relationship=" +
        encodeURIComponent(relationship) +

        "&context=" +
        encodeURIComponent(context) +

        "&mode=normal"
    )

    .then(response =>
    {

        return response.text();

    })

    .then(data =>
    {

        document.getElementById(
            "status"
        ).innerHTML =
            data;

        document.getElementById("name").value = "";
        document.getElementById("relationship").value = "";
        document.getElementById("context").value = "";
        document.getElementById("preview").style.display = "none";
        document.getElementById("preview").src = "";

    })

    .catch(error =>
    {

        console.log(
            "Normal save error:",
            error
        );


        document.getElementById(
            "status"
        ).innerHTML =
            "Save Failed";

    });

}


// ============================================================
// SAVE PENDING PERSON
// ============================================================

function savePending()
{

    let name =
        document.getElementById(
            "pendingName"
        ).value.trim();


    let relationship =
        document.getElementById(
            "pendingRelationship"
        ).value.trim();


    let context =
        document.getElementById(
            "pendingContext"
        ).value.trim();


    if(!name || !relationship)
    {

        document.getElementById(
            "status"
        ).innerHTML =
            "Please enter name and relationship";


        return;

    }


    const saveButton =
        document.getElementById(
            "savePendingButton"
        );


    saveButton.disabled = true;


    saveButton.innerHTML =
        "Saving Person...";


    document.getElementById(
        "status"
    ).innerHTML =
        "Adding person to Echo memory...";


    fetch(
        "/saveinfo?name=" +
        encodeURIComponent(name) +

        "&relationship=" +
        encodeURIComponent(relationship) +

        "&context=" +
        encodeURIComponent(context) +

        "&mode=pending"
    )

    .then(response =>
    {

        if(!response.ok)
        {
            throw new Error(
                "ESP32 returned HTTP " +
                response.status
            );
        }

        return response.text();

    })

    .then(data =>
    {

        console.log(
            "Pending save response:",
            data
        );


        document.getElementById(
            "status"
        ).innerHTML =
            "Person added to Echo memory";


        document.getElementById(
            "pendingName"
        ).value = "";


        document.getElementById(
            "pendingRelationship"
        ).value = "";


        document.getElementById(
            "pendingContext"
        ).value = "";


        document.getElementById(
            "pendingPreview"
        ).src = "";


        saveButton.disabled = false;

        saveButton.innerHTML =
            "Save Person to Echo";


        setTimeout(
            checkPending,
            1000
        );

    })

    .catch(error =>
    {

        console.log(
            "Pending save error:",
            error
        );


        document.getElementById(
            "status"
        ).innerHTML =
            "Pending save failed";


        saveButton.disabled = false;

        saveButton.innerHTML =
            "Save Person to Echo";

    });

}


</script>


</body>

</html>

)rawliteral";
}

void handleRoot() { server.send(200, "text/html", htmlPage()); }

bool storeLatestCapture(camera_fb_t *fb)
{
    if (!fb || !fb->buf || fb->len == 0)
    {
        return false;
    }

    uint8_t *newBuffer = (uint8_t *)ps_malloc(fb->len);

    if (!newBuffer)
    {
        Serial.println("[CAMERA] PSRAM allocation failed");
        return false;
    }

    memcpy(newBuffer, fb->buf, fb->len);

    if (latestCapture != nullptr)
    {
        free(latestCapture);
        latestCapture = nullptr;
        latestCaptureLen = 0;
    }

    latestCapture = newBuffer;
    latestCaptureLen = fb->len;

    return true;
}
void handleCaptureImage()
{
    if (latestCapture == nullptr || latestCaptureLen == 0)
    {
        server.send(
            404,
            "text/plain",
            "No captured image"
        );

        return;
    }

    server.sendHeader(
        "Cache-Control",
        "no-cache, no-store, must-revalidate"
    );

    server.sendHeader(
        "Pragma",
        "no-cache"
    );

    server.sendHeader(
        "Expires",
        "0"
    );

    server.setContentLength(latestCaptureLen);

    server.send(
        200,
        "image/jpeg",
        ""
    );

    server.client().write(
        latestCapture,
        latestCaptureLen
    );

    Serial.print("[CAMERA] Latest image served: ");
    Serial.print(latestCaptureLen);
    Serial.println(" bytes");
}

void saveCaptureToSD(camera_fb_t *fb)
{
    if (!sdReady)
    {
        Serial.println("[SD] SD card not ready");
        return;
    }

    if (!fb || !fb->buf || fb->len == 0)
    {
        Serial.println("[SD] Invalid camera frame");
        return;
    }

    // Remove the previous capture so we don't append to it
    if (SD.exists("/capture.jpg"))
    {
        SD.remove("/capture.jpg");
    }

    File file = SD.open("/capture.jpg", FILE_WRITE);

    if (!file)
    {
        Serial.println("[SD] Failed to open /capture.jpg");
        return;
    }

    size_t written = file.write(fb->buf, fb->len);

    file.close();

    if (written != fb->len)
    {
        Serial.println("[SD] Failed to save complete image");
        return;
    }

    Serial.print("[SD] Capture saved: ");
    Serial.print(written);
    Serial.println(" bytes");
}

void handleCaptureEnroll()
{
    Serial.println("[CAMERA] Enrollment capture requested");

    camera_fb_t *fb = getStableFrame(1);

    if (!fb)
    {
        server.send(
            500,
            "text/plain",
            "Capture failed"
        );

        return;
    }

    bool stored = storeLatestCapture(fb);

size_t imageSize = fb->len;

    esp_camera_fb_return(fb);

    if (!stored)
    {
        server.send(
            500,
            "text/plain",
            "Image storage failed"
        );

        return;
    }

    server.send(
        200,
        "text/plain",
        "OK"
    );

    Serial.print("[CAMERA] Fresh enrollment image: ");
    Serial.print(imageSize);
    Serial.println(" bytes");
}
// ─── Compatibility recognition capture endpoint. ───
void handleRecognitionCapture()
{
    Serial.println("[CAMERA] Recognition capture requested");

    camera_fb_t *fb = getStableFrame(1);

    if (!fb)
    {
        server.send(
            500,
            "text/plain",
            "FAILED"
        );

        return;
    }

    // Recognition uses the fresh frame directly.
    // No SD save is needed here.
    size_t imageSize = fb->len;

    esp_camera_fb_return(fb);

    server.send(
        200,
        "text/plain",
        "OK"
    );

    Serial.print("[CAMERA] Recognition capture complete: ");
    Serial.print(imageSize);
    Serial.println(" bytes");
}
void handleRecognitionStatus() {

  String file = getOldestRecognitionFile();

  if (file == "") {
    server.send(
        200,
        "text/plain",
        "0"
    );
    return;
  }

  server.send(
      200,
      "text/plain",
      "1"
  );
}
void handleRecognitionImage() {

  String file = getOldestRecognitionFile();

  if (file == "") {

    server.send(
        404,
        "text/plain",
        "No recognition image"
    );

    return;
  }

  File imageFile = SD.open(
      file,
      FILE_READ
  );

  if (!imageFile) {

    server.send(
        404,
        "text/plain",
        "Recognition image unavailable"
    );

    return;
  }

  server.streamFile(
      imageFile,
      "image/jpeg"
  );

  imageFile.close();

  currentRecognitionFile = file;

  Serial.print("Sent recognition image: ");
  Serial.println(file);
}
void handleRecognitionMatched()
{
    String file = getOldestRecognitionFile();

    if (file == "")
    {
        server.send(
            404,
            "text/plain",
            "No recognition image"
        );

        return;
    }

    if (SD.remove(file))
    {
        Serial.print("Matched image deleted: ");
        Serial.println(file);

        server.send(
            200,
            "text/plain",
            "deleted"
        );
    }
    else
    {
        server.send(
            500,
            "text/plain",
            "delete failed"
        );
    }
}
void handleRecognitionUnknown() {

  String file = getOldestRecognitionFile();

  if (file == "") {

    server.send(
        404,
        "text/plain",
        "No recognition image"
    );

    return;
  }

  if (SD.exists("/pending.jpg")) {
    SD.remove("/pending.jpg");
  }

  if (SD.rename(
      file,
      "/pending.jpg"
  )) {

    Serial.println(
        "Unknown person moved to /pending.jpg"
    );

    server.send(
        200,
        "text/plain",
        "pending"
    );

  } else {

    server.send(
        500,
        "text/plain",
        "Could not move to pending"
    );
  }
}
void handleRecognitionNoFace() {

  String file = getOldestRecognitionFile();

  if (file == "") {

    server.send(
        404,
        "text/plain",
        "No recognition image"
    );

    return;
  }

  if (SD.remove(file)) {

    Serial.print("No-face image deleted: ");
    Serial.println(file);

    server.send(
        200,
        "text/plain",
        "deleted"
    );

  } else {

    server.send(
        500,
        "text/plain",
        "delete failed"
    );
  }
}
void handleCaptureRecognition() {

  if (captureRecognitionToSD()) {

    server.send(
        200,
        "text/plain",
        "captured"
    );

  } else {

    server.send(
        500,
        "text/plain",
        "capture failed"
    );
  }
}
// ─── Fast recognition path — serves the frame directly from memory (no SD write) ───
void handleFrameJpg()
{
    unsigned long start = millis();

    // FIX: bumped from discardCount=0 to 1, for the same freshness
    // reason as handleCaptureEnroll above.
    camera_fb_t *fb = getStableFrame(1);

    if (!fb)
    {
        logMsg(
            "CAMERA",
            "Recognition frame failed"
        );

        server.send(
            500,
            "text/plain",
            "FAILED"
        );

        return;
    }

    unsigned long captureTime = millis();

    server.setContentLength(fb->len);

    server.send(
        200,
        "image/jpeg",
        ""
    );

    server.client().write(
        fb->buf,
        fb->len
    );

    unsigned long sendTime = millis();

    esp_camera_fb_return(fb);

    logMsg(
        "PERF",
        "Recognition camera: " +
        String(captureTime - start) +
        " ms | WiFi send: " +
        String(sendTime - captureTime) +
        " ms | Total: " +
        String(sendTime - start) +
        " ms"
    );
}

void handleButtonStatus()
{
    if (buttonEvent)
    {
        buttonEvent = false;
        server.send(200, "text/plain", "1");
    }
    else
    {
        server.send(200, "text/plain", "0");
    }
}
void handlePendingImage()
{
    if (!sdReady)
    {
        server.send(
            500,
            "text/plain",
            "SD unavailable"
        );
        return;
    }

    if (!SD.exists("/pending.jpg"))
    {
        server.send(
            404,
            "text/plain",
            "No pending image"
        );
        return;
    }

    File file = SD.open(
        "/pending.jpg",
        FILE_READ
    );

    if (!file)
    {
        server.send(
            500,
            "text/plain",
            "Could not open pending image"
        );
        return;
    }

    server.sendHeader(
        "Cache-Control",
        "no-cache, no-store, must-revalidate"
    );

    server.sendHeader(
        "Pragma",
        "no-cache"
    );

    server.sendHeader(
        "Expires",
        "0"
    );

    server.streamFile(
        file,
        "image/jpeg"
    );

    file.close();

    logMsg(
        "PENDING",
        "Pending image served to caretaker"
    );
}
void handlePendingStatus()
{
    if (!sdReady)
    {
        server.send(
            200,
            "text/plain",
            "NO"
        );

        return;
    }

    bool exists = SD.exists("/pending.jpg");

    if (exists)
    {
        server.send(
            200,
            "text/plain",
            "YES"
        );
    }
    else
    {
        server.send(
            200,
            "text/plain",
            "NO"
        );
    }
}
void handleClearPending()
{
    if (!sdReady)
    {
        pendingApproval = false;

        server.send(
            200,
            "text/plain",
            "CLEARED"
        );

        return;
    }

    if (SD.exists("/pending.jpg"))
    {
        if (SD.remove("/pending.jpg"))
        {
            logMsg(
                "PENDING",
                "Pending image removed"
            );
        }
        else
        {
            logMsg(
                "PENDING",
                "Failed to remove pending image"
            );
        }
    }

    pendingApproval = false;

    server.send(
        200,
        "text/plain",
        "CLEARED"
    );
}

void handleUploadPending()
{
    HTTPUpload &upload = server.upload();

    switch (upload.status)
    {
        case UPLOAD_FILE_START:
        {
            pendingUploadSuccess = false;

            logMsg(
                "PENDING",
                "Receiving pending image..."
            );

            if (!sdReady)
            {
                logMsg(
                    "PENDING",
                    "SD card unavailable"
                );

                return;
            }

            if (SD.exists("/pending.jpg"))
            {
                SD.remove("/pending.jpg");

                logMsg(
                    "PENDING",
                    "Old pending image removed"
                );
            }

            pendingUploadFile = SD.open(
                "/pending.jpg",
                FILE_WRITE
            );

            if (!pendingUploadFile)
            {
                logMsg(
                    "PENDING",
                    "Could not create /pending.jpg"
                );

                return;
            }

            logMsg(
                "PENDING",
                "Pending image file opened"
            );

            break;
        }


        case UPLOAD_FILE_WRITE:
        {
            if (pendingUploadFile)
            {
                size_t written = pendingUploadFile.write(
                    upload.buf,
                    upload.currentSize
                );

                if (written != upload.currentSize)
                {
                    logMsg(
                        "PENDING",
                        "Warning: incomplete SD write"
                    );
                }
            }

            break;
        }


        case UPLOAD_FILE_END:
        {
            if (pendingUploadFile)
            {
                pendingUploadFile.close();
            }

            if (SD.exists("/pending.jpg"))
            {
                File check = SD.open("/pending.jpg", FILE_READ);

                if (check)
                {
                    size_t sz = check.size();
                    check.close();

                    if (sz > 100)
                    {
                        pendingUploadSuccess = true;
                        pendingApproval = true;

                        logMsg(
                            "PENDING",
                            "Pending image verified on SD: " +
                            String(sz) + " bytes"
                        );

                        logMsg(
                            "PENDING",
                            "Caretaker portal can now display pending person"
                        );
                    }
                    else
                    {
                        logMsg(
                            "PENDING",
                            "Pending image too small (" +
                            String(sz) +
                            " bytes) — treating upload as failed"
                        );
                    }
                }
                else
                {
                    logMsg(
                        "PENDING",
                        "Could not reopen pending image to verify — treating upload as failed"
                    );
                }
            }
            else
            {
                logMsg(
                    "PENDING",
                    "Pending image missing after write — upload failed"
                );
            }

            break;
        }


        case UPLOAD_FILE_ABORTED:
        {
            if (pendingUploadFile)
            {
                pendingUploadFile.close();
            }

            if (sdReady && SD.exists("/pending.jpg"))
            {
                SD.remove("/pending.jpg");
            }

            pendingApproval = false;
            pendingUploadSuccess = false;

            logMsg(
                "PENDING",
                "Pending image upload aborted"
            );

            break;
        }
    }
}

void handleUploadPendingDone()
{
    if (pendingUploadSuccess)
    {
        server.send(200, "text/plain", "Pending image uploaded");
    }
    else
    {
        server.send(500, "text/plain", "Pending image upload failed");
    }
}

void handleSaveInfo()
{
    String name = server.arg("name");
    String relationship = server.arg("relationship");
    String context = server.arg("context");
    String mode = server.arg("mode");

    name.trim();
    relationship.trim();
    context.trim();
    mode.trim();

    if (name.length() == 0)
    {
        server.send(
            400,
            "text/plain",
            "Name Required"
        );

        return;
    }

    if (relationship.length() == 0)
    {
        server.send(
            400,
            "text/plain",
            "Relationship Required"
        );

        return;
    }

    savedName = name;
    savedRelationship = relationship;
    savedContext = context;

    if (mode == "pending")
    {
        pendingApproval = true;

        logMsg(
            "PENDING",
            "Caretaker entered details for pending person"
        );
    }
    else
    {
        pendingApproval = false;

        logMsg(
            "ENROLL",
            "Normal enrollment metadata received"
        );
    }

    metaSaved = true;
    enrollRequested = true;

    logMsg(
        "ENROLL",
        "Metadata Saved"
    );

    logMsg(
        "ENROLL",
        "Name: " + savedName
    );

    logMsg(
        "ENROLL",
        "Relationship: " + savedRelationship
    );

    logMsg(
        "ENROLL",
        "Mode: " + mode
    );

    server.send(
        200,
        "text/plain",
        "Saved Successfully"
    );
}
void handleMeta()
{
    if (!metaSaved)
    {
        server.send(
            200,
            "text/plain",
            "NO_META"
        );

        return;
    }

    String data;

    data += "name=";
    data += savedName;
    data += "\n";

    data += "relationship=";
    data += savedRelationship;
    data += "\n";

    data += "context=";
    data += savedContext;
    data += "\n";

    if (pendingApproval)
    {
        data += "mode=pending\n";
        data += "pending_file=latest\n";
    }
    else
    {
        data += "mode=normal\n";
    }

    server.send(
        200,
        "text/plain",
        data
    );
}
void handleClearMeta()
{
    metaSaved = false;
    enrollRequested = false;
    pendingApproval = false;

    savedName = "";
    savedRelationship = "";
    savedContext = "";

    server.send(
        200,
        "text/plain",
        "CLEARED"
    );

    logMsg(
        "ENROLL",
        "Metadata cleared"
    );
}
void setupWiFiServer()
{
    WiFi.mode(WIFI_AP);

    IPAddress local_IP(
        192, 168, 4, 1
    );

    IPAddress gateway(
        192, 168, 4, 1
    );

    IPAddress subnet(
        255, 255, 255, 0
    );

    WiFi.softAPConfig(
        local_IP,
        gateway,
        subnet
    );

    if (!WiFi.softAP(
            AP_SSID,
            AP_PASS))
    {
        logMsg(
            "WIFI",
            "Failed to start Access Point"
        );

        return;
    }

    logMsg(
        "WIFI",
        "SSID: " + String(AP_SSID)
    );

    logMsg(
        "WIFI",
        "IP: " + WiFi.softAPIP().toString()
    );


    // ─────────────────────────────────────────
    // CARETAKER WEB PORTAL
    // ─────────────────────────────────────────

    server.on(
        "/",
        HTTP_GET,
        handleRoot
    );


    // ─────────────────────────────────────────
    // ENROLLMENT / CAPTURE
    // ─────────────────────────────────────────

    server.on(
        "/capture.jpg",
        HTTP_GET,
        handleCaptureImage
    );

    server.on(
        "/captureEnroll",
        HTTP_GET,
        handleCaptureEnroll
    );

    server.on(
    "/captureRecognition",
    HTTP_GET,
    handleCaptureRecognition
);

    server.on(
    "/recognitionStatus",
    HTTP_GET,
    handleRecognitionStatus
);

    server.on(
    "/recognition.jpg",
    HTTP_GET,
    handleRecognitionImage
);

    server.on(
    "/recognitionMatched",
    HTTP_GET,
    handleRecognitionMatched
);

    server.on(
    "/recognitionUnknown",
    HTTP_GET,
    handleRecognitionUnknown
);

    server.on(
    "/recognitionNoFace",
    HTTP_GET,
    handleRecognitionNoFace
);
    // ─────────────────────────────────────────
    // RECOGNITION
    // ─────────────────────────────────────────

    // Fresh camera frame for recognition.
    // Python should use /frame.jpg.
    server.on(
        "/frame.jpg",
        HTTP_GET,
        handleFrameJpg
    );

    // Keep this endpoint for compatibility
    // with any existing code that may still call it.
    server.on(
        "/captureRecognize",
        HTTP_GET,
        handleRecognitionCapture
    );


    // ─────────────────────────────────────────
    // PENDING PERSON
    // ─────────────────────────────────────────

    server.on(
        "/pending.jpg",
        HTTP_GET,
        handlePendingImage
    );

    server.on(
        "/pendingStatus",
        HTTP_GET,
        handlePendingStatus
    );

    server.on(
        "/clearPending",
        HTTP_GET,
        handleClearPending
    );

    server.on(
        "/uploadPending",
        HTTP_POST,
        handleUploadPendingDone,
        handleUploadPending
    );


    // ─────────────────────────────────────────
    // CARETAKER METADATA
    // ─────────────────────────────────────────

    server.on(
        "/saveinfo",
        HTTP_GET,
        handleSaveInfo
    );

    server.on(
        "/meta",
        HTTP_GET,
        handleMeta
    );

    server.on(
        "/clear",
        HTTP_GET,
        handleClearMeta
    );


    // ─────────────────────────────────────────
    // ONBOARD MICROPHONE
    // ─────────────────────────────────────────

    server.on(
        "/recordAudio",
        HTTP_GET,
        handleRecordAudio
    );
server.on("/buttonStatus", HTTP_GET, handleButtonStatus);
    // ─────────────────────────────────────────
// RECOGNITION LOG
// ─────────────────────────────────────────

server.on(
    "/logRecognition",
    HTTP_GET,
    handleRecognitionLog
);
// ============================================================
// FACE DATABASE / ENROLLMENT STORAGE
// ============================================================

server.on(
    "/faceDatabase",
    HTTP_GET,
    handleFaceDatabase
);

server.on(
    "/uploadFaceDatabase",
    HTTP_POST,
    []()
    {
        if (faceDatabaseUploadSuccess)
        {
            server.send(
                200,
                "text/plain",
                "Face database uploaded"
            );
        }
        else
        {
            server.send(
                500,
                "text/plain",
                "Face database upload failed"
            );
        }
    },
    handleUploadFaceDatabase
);

server.on(
    "/saveKnownPerson",
    HTTP_GET,
    handleSaveKnownPerson
);

server.on(
    "/savePendingPerson",
    HTTP_GET,
    handleSavePendingPerson
);

// ─────────────────────────────────────────
// PHONE (ANDROID) FACE DATABASE + KNOWN FACES
// ─────────────────────────────────────────

server.on(
    "/faceDatabaseMobile",
    HTTP_GET,
    handleMobileFaceDatabase
);

server.on(
    "/uploadFaceDatabaseMobile",
    HTTP_POST,
    handleUploadMobileFaceDatabaseDone,
    handleUploadMobileFaceDatabase
);

server.on(
    "/knownFacesList",
    HTTP_GET,
    handleKnownFacesList
);

server.on(
    "/knownFaceFile",
    HTTP_GET,
    handleKnownFaceFile
);
    // ─────────────────────────────────────────
    // SPEAKER / AUDIO
    // ─────────────────────────────────────────

    server.on(
        "/uploadSpeech",
        HTTP_POST,

        []()
        {
            server.send(
                200,
                "text/plain",
                "Speech uploaded"
            );
        },

        handleUploadSpeech
    );


    // ─────────────────────────────────────────
    // START SERVER
    // ─────────────────────────────────────────

    server.begin();

    logMsg(
        "SERVER",
        "HTTP server started"
    );
}
bool initSDCard()
{
    logMsg("SD", "Initializing...");

    SPI.begin();

    if (!SD.begin(SD_CARD_CS))
    {
        logMsg("SD", "Begin FAILED");
        return false;
    }

    uint8_t type = SD.cardType();

    if (type == CARD_NONE)
    {
        logMsg("SD", "No card detected");
        return false;
    }

    logMsg(
        "SD",
        "OK — " +
        String(SD.cardSize() / 1024 / 1024) +
        " MB"
    );

    return true;
}
bool ensureRecognitionDirectory() {
    if (!sdReady) {
        return false;
    }

    if (!SD.exists(RECOGNITION_DIR)) {
        if (!SD.mkdir(RECOGNITION_DIR)) {
            Serial.println("Failed to create recognition directory");
            return false;
        }
    }

    return true;
}
// ============================================================
// KNOWN FACES DIRECTORY
// ============================================================

bool ensureKnownFacesDirectory()
{
    if (!sdReady)
    {
        return false;
    }

    if (!SD.exists(KNOWN_FACES_DIR))
    {
        if (!SD.mkdir(KNOWN_FACES_DIR))
        {
            logMsg(
                "SD",
                "Failed to create known_faces directory"
            );

            return false;
        }
    }

    return true;
}


// ============================================================
// LOG DIRECTORY
// ============================================================

bool ensureLogsDirectory()
{
    if (!sdReady)
    {
        return false;
    }

    if (!SD.exists(LOGS_DIR))
    {
        if (!SD.mkdir(LOGS_DIR))
        {
            logMsg(
                "SD",
                "Failed to create logs directory"
            );

            return false;
        }
    }

    return true;
}


// ============================================================
// SAFE FILE NAME
// ============================================================

String sanitizeFilePart(String value)
{
    value.trim();

    String result = "";

    for (size_t i = 0; i < value.length(); i++)
    {
        char c = value.charAt(i);

        if (
            (c >= 'a' && c <= 'z') ||
            (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') ||
            c == '_' ||
            c == '-'
        )
        {
            result += c;
        }
        else if (c == ' ')
        {
            result += '_';
        }
        else
        {
            result += '_';
        }
    }

    if (result.length() == 0)
    {
        result = "person";
    }

    return result;
}


// ============================================================
// JSON ESCAPE
// ============================================================

String jsonEscape(String value)
{
    String result = "";

    for (size_t i = 0; i < value.length(); i++)
    {
        char c = value.charAt(i);

        if (c == '\\')
        {
            result += "\\\\";
        }
        else if (c == '"')
        {
            result += "\\\"";
        }
        else if (c == '\n')
        {
            result += "\\n";
        }
        else if (c == '\r')
        {
            result += "\\r";
        }
        else if (c == '\t')
        {
            result += "\\t";
        }
        else
        {
            result += c;
        }
    }

    return result;
}
// ============================================================
// SEND FACE DATABASE TO PYTHON
//
// Python downloads /face_encodings.pkl at startup.
// ESP32 treats the file as opaque binary data.
// Python creates/reads the pickle.
// ============================================================

void handleFaceDatabase()
{
    if (!sdReady)
    {
        server.send(
            500,
            "text/plain",
            "SD unavailable"
        );

        return;
    }

    if (!SD.exists(FACE_DATABASE_FILE))
    {
        server.send(
            404,
            "text/plain",
            "Face database not found"
        );

        return;
    }

    File file = SD.open(
        FACE_DATABASE_FILE,
        FILE_READ
    );

    if (!file)
    {
        server.send(
            500,
            "text/plain",
            "Could not open face database"
        );

        return;
    }

    server.sendHeader(
        "Cache-Control",
        "no-cache, no-store, must-revalidate"
    );

    server.setContentLength(
        file.size()
    );

    server.streamFile(
        file,
        "application/octet-stream"
    );

    file.close();

    logMsg(
        "FACE_DB",
        "Face database sent to Python"
    );
}
// ============================================================
// RECEIVE UPDATED FACE DATABASE FROM PYTHON
// ============================================================

void handleUploadFaceDatabase()
{
    HTTPUpload &upload =
        server.upload();

    switch (upload.status)
    {
        case UPLOAD_FILE_START:
        {
            faceDatabaseUploadSuccess = false;

            logMsg(
                "FACE_DB",
                "Receiving updated face database..."
            );

            if (!sdReady)
            {
                logMsg(
                    "FACE_DB",
                    "SD unavailable"
                );

                return;
            }

            if (SD.exists(FACE_DATABASE_FILE))
            {
                SD.remove(
                    FACE_DATABASE_FILE
                );
            }

            faceDatabaseUploadFile =
                SD.open(
                    FACE_DATABASE_FILE,
                    FILE_WRITE
                );

            if (!faceDatabaseUploadFile)
            {
                logMsg(
                    "FACE_DB",
                    "Could not create face_encodings.pkl"
                );

                return;
            }

            break;
        }

        case UPLOAD_FILE_WRITE:
        {
            if (faceDatabaseUploadFile)
            {
                size_t written =
                    faceDatabaseUploadFile.write(
                        upload.buf,
                        upload.currentSize
                    );

                if (
                    written !=
                    upload.currentSize
                )
                {
                    logMsg(
                        "FACE_DB",
                        "Database write incomplete"
                    );
                }
            }

            break;
        }

        case UPLOAD_FILE_END:
        {
            if (faceDatabaseUploadFile)
            {
                faceDatabaseUploadFile.close();
            }

            if (
                SD.exists(
                    FACE_DATABASE_FILE
                )
            )
            {
                File check =
                    SD.open(
                        FACE_DATABASE_FILE,
                        FILE_READ
                    );

                if (check)
                {
                    size_t size =
                        check.size();

                    check.close();

                    if (size > 100)
                    {
                        faceDatabaseUploadSuccess =
                            true;

                        logMsg(
                            "FACE_DB",
                            "Database saved: " +
                            String(size) +
                            " bytes"
                        );
                    }
                }
            }

            break;
        }

        case UPLOAD_FILE_ABORTED:
        {
            if (faceDatabaseUploadFile)
            {
                faceDatabaseUploadFile.close();
            }

            if (
                sdReady &&
                SD.exists(
                    FACE_DATABASE_FILE
                )
            )
            {
                SD.remove(
                    FACE_DATABASE_FILE
                );
            }

            faceDatabaseUploadSuccess =
                false;

            logMsg(
                "FACE_DB",
                "Database upload aborted"
            );

            break;
        }
    }
}
// ============================================================
// PHONE FACE DATABASE — SEND /face_db_mobile.json TO THE PHONE
//
// The phone creates and reads this JSON file. The ESP32 only
// stores it, exactly like it stores the laptop's pickle.
// ============================================================

void handleMobileFaceDatabase()
{
    if (!sdReady)
    {
        server.send(
            500,
            "text/plain",
            "SD unavailable"
        );

        return;
    }

    if (!SD.exists(MOBILE_FACE_DATABASE_FILE))
    {
        server.send(
            404,
            "text/plain",
            "Face database not found"
        );

        return;
    }

    File file = SD.open(
        MOBILE_FACE_DATABASE_FILE,
        FILE_READ
    );

    if (!file)
    {
        server.send(
            500,
            "text/plain",
            "Could not open face database"
        );

        return;
    }

    server.sendHeader(
        "Cache-Control",
        "no-cache, no-store, must-revalidate"
    );

    server.streamFile(
        file,
        "application/json"
    );

    file.close();

    logMsg(
        "FACE_DB",
        "Phone face database sent"
    );
}


// ============================================================
// PHONE FACE DATABASE — RECEIVE /face_db_mobile.json
//
// Written to a temporary file first and only swapped in when
// the upload completes, so a failed upload never destroys the
// existing database.
// ============================================================

void handleUploadMobileFaceDatabase()
{
    HTTPUpload &upload =
        server.upload();

    switch (upload.status)
    {
        case UPLOAD_FILE_START:
        {
            mobileDatabaseUploadSuccess = false;

            logMsg(
                "FACE_DB",
                "Receiving phone face database..."
            );

            if (!sdReady)
            {
                logMsg(
                    "FACE_DB",
                    "SD unavailable"
                );

                return;
            }

            if (SD.exists(MOBILE_FACE_DATABASE_TEMP))
            {
                SD.remove(
                    MOBILE_FACE_DATABASE_TEMP
                );
            }

            mobileDatabaseUploadFile =
                SD.open(
                    MOBILE_FACE_DATABASE_TEMP,
                    FILE_WRITE
                );

            if (!mobileDatabaseUploadFile)
            {
                logMsg(
                    "FACE_DB",
                    "Could not create face_db_mobile.tmp"
                );
            }

            break;
        }

        case UPLOAD_FILE_WRITE:
        {
            if (mobileDatabaseUploadFile)
            {
                size_t written =
                    mobileDatabaseUploadFile.write(
                        upload.buf,
                        upload.currentSize
                    );

                if (written != upload.currentSize)
                {
                    logMsg(
                        "FACE_DB",
                        "Phone database write incomplete"
                    );

                    mobileDatabaseUploadFile.close();
                }
            }

            break;
        }

        case UPLOAD_FILE_END:
        {
            if (mobileDatabaseUploadFile)
            {
                mobileDatabaseUploadFile.close();
            }

            if (!sdReady || !SD.exists(MOBILE_FACE_DATABASE_TEMP))
            {
                break;
            }

            File check =
                SD.open(
                    MOBILE_FACE_DATABASE_TEMP,
                    FILE_READ
                );

            size_t size = 0;

            if (check)
            {
                size = check.size();
                check.close();
            }

            if (size != upload.totalSize || size == 0)
            {
                logMsg(
                    "FACE_DB",
                    "Phone database size mismatch — keeping previous copy"
                );

                SD.remove(
                    MOBILE_FACE_DATABASE_TEMP
                );

                break;
            }

            if (SD.exists(MOBILE_FACE_DATABASE_FILE))
            {
                SD.remove(
                    MOBILE_FACE_DATABASE_FILE
                );
            }

            if (SD.rename(
                    MOBILE_FACE_DATABASE_TEMP,
                    MOBILE_FACE_DATABASE_FILE))
            {
                mobileDatabaseUploadSuccess = true;

                logMsg(
                    "FACE_DB",
                    "Phone face database saved: " +
                    String(size) +
                    " bytes"
                );
            }
            else
            {
                logMsg(
                    "FACE_DB",
                    "Could not rename phone database file"
                );
            }

            break;
        }

        case UPLOAD_FILE_ABORTED:
        {
            if (mobileDatabaseUploadFile)
            {
                mobileDatabaseUploadFile.close();
            }

            if (sdReady && SD.exists(MOBILE_FACE_DATABASE_TEMP))
            {
                SD.remove(
                    MOBILE_FACE_DATABASE_TEMP
                );
            }

            mobileDatabaseUploadSuccess = false;

            logMsg(
                "FACE_DB",
                "Phone database upload aborted"
            );

            break;
        }
    }
}

void handleUploadMobileFaceDatabaseDone()
{
    if (mobileDatabaseUploadSuccess)
    {
        server.send(
            200,
            "text/plain",
            "Face database uploaded"
        );
    }
    else
    {
        server.send(
            500,
            "text/plain",
            "Face database upload failed"
        );
    }
}


// ============================================================
// LIST /known_faces PHOTOS (one base name per line, no ".jpg")
// Used by the phone to rebuild face data from stored photos.
// ============================================================

void handleKnownFacesList()
{
    if (!sdReady)
    {
        server.send(
            500,
            "text/plain",
            "SD unavailable"
        );

        return;
    }

    String listing = "";

    if (SD.exists(KNOWN_FACES_DIR))
    {
        File dir = SD.open(KNOWN_FACES_DIR);

        if (dir && dir.isDirectory())
        {
            File entry = dir.openNextFile();

            while (entry)
            {
                if (!entry.isDirectory())
                {
                    String name = entry.name();

                    // Some core versions return the full path
                    int slash = name.lastIndexOf('/');

                    if (slash >= 0)
                    {
                        name = name.substring(slash + 1);
                    }

                    if (name.endsWith(".jpg"))
                    {
                        listing += name.substring(
                            0,
                            name.length() - 4
                        );

                        listing += "\n";
                    }
                }

                entry.close();
                entry = dir.openNextFile();
            }
        }

        if (dir)
        {
            dir.close();
        }
    }

    server.sendHeader(
        "Cache-Control",
        "no-cache, no-store, must-revalidate"
    );

    server.send(
        200,
        "text/plain",
        listing
    );

    logMsg(
        "FACE_DB",
        "Known faces list sent"
    );
}


// ============================================================
// SEND ONE FILE FROM /known_faces  (?name=<base>.jpg or .txt)
// ============================================================

void handleKnownFaceFile()
{
    if (!sdReady)
    {
        server.send(
            500,
            "text/plain",
            "SD unavailable"
        );

        return;
    }

    String name = server.arg("name");

    name.trim();

    bool validExt =
        name.endsWith(".jpg") ||
        name.endsWith(".txt");

    if (
        name.length() == 0 ||
        !validExt ||
        name.indexOf('/') >= 0 ||
        name.indexOf('\\') >= 0 ||
        name.indexOf("..") >= 0
    )
    {
        server.send(
            400,
            "text/plain",
            "Invalid file name"
        );

        return;
    }

    String path =
        String(KNOWN_FACES_DIR) +
        "/" +
        name;

    if (!SD.exists(path))
    {
        server.send(
            404,
            "text/plain",
            "Known face file not found"
        );

        return;
    }

    File file = SD.open(
        path,
        FILE_READ
    );

    if (!file)
    {
        server.send(
            500,
            "text/plain",
            "Could not open known face file"
        );

        return;
    }

    server.streamFile(
        file,
        name.endsWith(".jpg")
            ? "image/jpeg"
            : "text/plain"
    );

    file.close();
}


// ============================================================
// SAVE NORMAL KNOWN PERSON TO SD
// ============================================================

bool saveKnownPersonToSD(
    String name,
    String relationship,
    String context
)
{
    if (!sdReady)
    {
        logMsg(
            "FACE_DB",
            "SD not ready"
        );

        return false;
    }

    if (!ensureKnownFacesDirectory())
    {
        return false;
    }

    if (
        latestCapture == nullptr ||
        latestCaptureLen == 0
    )
    {
        logMsg(
            "FACE_DB",
            "No enrollment image available"
        );

        return false;
    }

    String safeName =
        sanitizeFilePart(name);

    String basePath =
        String(KNOWN_FACES_DIR) +
        "/" +
        safeName;

    String imagePath =
        basePath + ".jpg";

    String contextPath =
        basePath + ".txt";

    // ----------------------------------------
    // Save captured face image
    // ----------------------------------------

    if (SD.exists(imagePath))
    {
        SD.remove(imagePath);
    }

    File imageFile =
        SD.open(
            imagePath,
            FILE_WRITE
        );

    if (!imageFile)
    {
        logMsg(
            "FACE_DB",
            "Failed to create known face image"
        );

        return false;
    }

    size_t written =
        imageFile.write(
            latestCapture,
            latestCaptureLen
        );

    imageFile.close();

    if (written != latestCaptureLen)
    {
        logMsg(
            "FACE_DB",
            "Failed to write complete face image"
        );

        if (SD.exists(imagePath))
        {
            SD.remove(imagePath);
        }

        return false;
    }

    // ----------------------------------------
    // Save person information
    // ----------------------------------------

    if (SD.exists(contextPath))
    {
        SD.remove(contextPath);
    }

    File contextFile =
        SD.open(
            contextPath,
            FILE_WRITE
        );

    if (!contextFile)
    {
        logMsg(
            "FACE_DB",
            "Failed to create context file"
        );

        return false;
    }

    contextFile.println(
        "Name: " + name
    );

    contextFile.println(
        "Relationship: " +
        relationship
    );

    contextFile.println(
        "Context: " +
        context
    );

    contextFile.close();

    logMsg(
        "FACE_DB",
        "Known person saved"
    );

    logMsg(
        "FACE_DB",
        "Image: " + imagePath
    );

    logMsg(
        "FACE_DB",
        "Context: " + contextPath
    );

    return true;
}


// ============================================================
// SAVE PENDING PERSON TO SD
// ============================================================

bool savePendingPersonToSD(
    String name,
    String relationship,
    String context
)
{
    if (!sdReady)
    {
        logMsg(
            "FACE_DB",
            "SD not ready"
        );

        return false;
    }

    if (!ensureKnownFacesDirectory())
    {
        return false;
    }

    if (!SD.exists("/pending.jpg"))
    {
        logMsg(
            "FACE_DB",
            "pending.jpg not found"
        );

        return false;
    }

    String safeName =
        sanitizeFilePart(name);

    String basePath =
        String(KNOWN_FACES_DIR) +
        "/" +
        safeName;

    String imagePath =
        basePath + ".jpg";

    String contextPath =
        basePath + ".txt";

    // ----------------------------------------
    // Open pending image
    // ----------------------------------------

    File source =
        SD.open(
            "/pending.jpg",
            FILE_READ
        );

    if (!source)
    {
        logMsg(
            "FACE_DB",
            "Failed to open pending.jpg"
        );

        return false;
    }

    // Remove old file if same person already exists
    if (SD.exists(imagePath))
    {
        SD.remove(imagePath);
    }

    File destination =
        SD.open(
            imagePath,
            FILE_WRITE
        );

    if (!destination)
    {
        source.close();

        logMsg(
            "FACE_DB",
            "Failed to create known face image"
        );

        return false;
    }

    uint8_t buffer[4096];

    while (source.available())
    {
        size_t bytesRead =
            source.read(
                buffer,
                sizeof(buffer)
            );

        if (bytesRead == 0)
        {
            break;
        }

        size_t bytesWritten =
            destination.write(
                buffer,
                bytesRead
            );

        if (bytesWritten != bytesRead)
        {
            source.close();
            destination.close();

            logMsg(
                "FACE_DB",
                "Failed during pending image copy"
            );

            return false;
        }
    }

    source.close();
    destination.close();

    // ----------------------------------------
    // Save person information
    // ----------------------------------------

    if (SD.exists(contextPath))
    {
        SD.remove(contextPath);
    }

    File contextFile =
        SD.open(
            contextPath,
            FILE_WRITE
        );

    if (!contextFile)
    {
        logMsg(
            "FACE_DB",
            "Failed to create context file"
        );

        return false;
    }

    contextFile.println(
        "Name: " + name
    );

    contextFile.println(
        "Relationship: " +
        relationship
    );

    contextFile.println(
        "Context: " +
        context
    );

    contextFile.close();

    // ----------------------------------------
    // Remove temporary pending image
    // ----------------------------------------

    if (SD.remove("/pending.jpg"))
    {
        logMsg(
            "FACE_DB",
            "pending.jpg removed"
        );
    }
    else
    {
        logMsg(
            "FACE_DB",
            "Warning: failed to remove pending.jpg"
        );
    }

    logMsg(
        "FACE_DB",
        "Pending person saved as known person"
    );

    logMsg(
        "FACE_DB",
        "Image: " + imagePath
    );

    logMsg(
        "FACE_DB",
        "Context: " + contextPath
    );

    return true;
}
// ============================================================
// FINALIZE NORMAL ENROLLMENT
// ============================================================

void handleSaveKnownPerson()
{
    String name =
        server.arg("name");

    String relationship =
        server.arg("relationship");

    String context =
        server.arg("context");

    name.trim();
    relationship.trim();
    context.trim();

    if (
        name.length() == 0 ||
        relationship.length() == 0
    )
    {
        server.send(
            400,
            "text/plain",
            "Name and relationship required"
        );

        return;
    }

    if (
        !saveKnownPersonToSD(
            name,
            relationship,
            context
        )
    )
    {
        server.send(
            500,
            "text/plain",
            "Could not save known person"
        );

        return;
    }

    server.send(
        200,
        "text/plain",
        "KNOWN_PERSON_SAVED"
    );
}
// ============================================================
// FINALIZE PENDING ENROLLMENT
// ============================================================

void handleSavePendingPerson()
{
    String name =
        server.arg("name");

    String relationship =
        server.arg("relationship");

    String context =
        server.arg("context");

    name.trim();
    relationship.trim();
    context.trim();

    if (
        name.length() == 0 ||
        relationship.length() == 0
    )
    {
        server.send(
            400,
            "text/plain",
            "Name and relationship required"
        );

        return;
    }

    if (
        !savePendingPersonToSD(
            name,
            relationship,
            context
        )
    )
    {
        server.send(
            500,
            "text/plain",
            "Could not save pending person"
        );

        return;
    }

    server.send(
        200,
        "text/plain",
        "PENDING_PERSON_SAVED"
    );
}
// ============================================================
// SAVE RECOGNITION LOG TO ESP32 SD
//
// Python sends:
// {
//   "timestamp": "...",
//   "name": "...",
//   "relationship": "...",
//   "context": "...",
//   "confidence": 0.82
// }
//
// ESP32 stores:
// /logs/log_YYYY-MM-DD.json
// ============================================================

void handleRecognitionLog()
{
    if (!sdReady)
    {
        server.send(
            500,
            "text/plain",
            "SD unavailable"
        );

        return;
    }

    if (!ensureLogsDirectory())
    {
        server.send(
            500,
            "text/plain",
            "Logs directory unavailable"
        );

        return;
    }

    String timestamp =
        server.arg("timestamp");

    String name =
        server.arg("name");

    String relationship =
        server.arg("relationship");

    String context =
        server.arg("context");

    String confidence =
        server.arg("confidence");

    timestamp.trim();
    name.trim();
    relationship.trim();
    context.trim();
    confidence.trim();

    if (timestamp.length() == 0)
    {
        timestamp =
            "unknown";
    }

    String datePart = timestamp;

    if (datePart.length() >= 10)
    {
        datePart =
            datePart.substring(
                0,
                10
            );
    }
    else
    {
        datePart = "unknown-date";
    }

    String logPath =
        String(LOGS_DIR) +
        "/log_" +
        datePart +
        ".json";

    String entry;

    entry += "{";
    entry += "\"timestamp\":\"";
    entry += jsonEscape(timestamp);
    entry += "\",";
    entry += "\"name\":\"";
    entry += jsonEscape(name);
    entry += "\",";
    entry += "\"relationship\":\"";
    entry += jsonEscape(relationship);
    entry += "\",";
    entry += "\"context\":\"";
    entry += jsonEscape(context);
    entry += "\",";
    entry += "\"confidence\":";
    entry += (
        confidence.length() > 0
        ? confidence
        : "0"
    );
    entry += "}";

    // Create a new JSON array if the file doesn't exist.
    if (!SD.exists(logPath))
    {
        File file =
            SD.open(
                logPath,
                FILE_WRITE
            );

        if (!file)
        {
            server.send(
                500,
                "text/plain",
                "Could not create log"
            );

            return;
        }

        file.print("[");
        file.print(entry);
        file.print("]");
        file.close();
    }
    else
    {
        // Read existing JSON array.
        File oldFile =
            SD.open(
                logPath,
                FILE_READ
            );

        if (!oldFile)
        {
            server.send(
                500,
                "text/plain",
                "Could not read log"
            );

            return;
        }

        size_t size =
            oldFile.size();

        String existing = "";

        while (oldFile.available())
        {
            existing +=
                (char)oldFile.read();
        }

        oldFile.close();

        existing.trim();

        if (
            existing.length() >= 2 &&
            existing.endsWith("]")
        )
        {
            existing.remove(
                existing.length() - 1
            );

            if (
                existing.length() > 1 &&
                !existing.endsWith("[")
            )
            {
                existing += ",";
            }

            existing += entry;
            existing += "]";

            SD.remove(logPath);

            File newFile =
                SD.open(
                    logPath,
                    FILE_WRITE
                );

            if (!newFile)
            {
                server.send(
                    500,
                    "text/plain",
                    "Could not rewrite log"
                );

                return;
            }

            newFile.print(existing);
            newFile.close();
        }
    }

    server.send(
        200,
        "text/plain",
        "LOG_SAVED"
    );

    logMsg(
        "LOG",
        "Recognition log saved to " +
        logPath
    );
}
void tuneCamera()
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) { logMsg("CAMERA", "tuneCamera: no sensor"); return; }
    s->set_brightness(s, 0);
    s->set_contrast(s, 1);
    s->set_saturation(s, 0);
    s->set_sharpness(s, 1);
    s->set_denoise(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_awb_gain(s, 1);
    s->set_wb_mode(s, 0);
    s->set_vflip(s, 1);
    s->set_hmirror(s, 0);
    logMsg("CAMERA", "Tuned");
}

camera_fb_t* getStableFrame(int discardCount)
{
    camera_fb_t *fb = NULL;

    // Discard old/stale frames
    for (int i = 0; i < discardCount; i++)
    {
        fb = esp_camera_fb_get();

        if (fb)
        {
            esp_camera_fb_return(fb);
        }

        delay(40);
    }

    // Capture the fresh frame
    fb = esp_camera_fb_get();

    if (!fb)
    {
        Serial.println("[CAMERA] Failed to get fresh frame");
        return NULL;
    }

    return fb;
}
bool captureRecognitionToSD() {

  if (!sdReady) {
    Serial.println("SD card not ready");
    return false;
  }

  if (!ensureRecognitionDirectory()) {
    return false;
  }

  camera_fb_t *fb = getStableFrame(1);

  if (!fb) {
    Serial.println("Failed to capture recognition frame");
    return false;
  }

  size_t frameLen = fb->len;

  String filename =
      String(RECOGNITION_DIR) +
      "/capture_" +
      String(millis()) +
      ".jpg";

  File file = SD.open(
      filename,
      FILE_WRITE
  );

  if (!file) {
    Serial.println("Failed to open recognition file");

    esp_camera_fb_return(fb);

    return false;
  }

  size_t written = file.write(
      fb->buf,
      frameLen
  );

  file.close();

  esp_camera_fb_return(fb);

  if (written != frameLen) {
    Serial.println("Recognition image write failed");

    if (SD.exists(filename)) {
      SD.remove(filename);
    }

    return false;
  }

  currentRecognitionFile = filename;

  Serial.print("Recognition image saved to SD: ");
  Serial.println(filename);

  return true;
}
String getOldestRecognitionFile() {

  if (!sdReady) {
    return "";
  }

  if (!SD.exists(RECOGNITION_DIR)) {
    return "";
  }

  File dir = SD.open(RECOGNITION_DIR);

  if (!dir || !dir.isDirectory()) {
    return "";
  }

  String oldestFile = "";
  uint32_t oldestTime = UINT32_MAX;

  File file = dir.openNextFile();

  while (file) {

    if (!file.isDirectory()) {

      String name = file.name();

      if (name.endsWith(".jpg")) {

        uint32_t t = file.getLastWrite();

        if (oldestFile == "" || t < oldestTime) {
          oldestFile = name;
          oldestTime = t;
        }
      }
    }

    file.close();

    file = dir.openNextFile();
  }

  dir.close();

  return oldestFile;
}
void playWavFromSD()
{
    if (!sdReady)
    {
        logMsg("AUDIO", "SD card not available");
        return;
    }

    File file = SD.open("/speech.wav", FILE_READ);

    if (!file)
    {
        logMsg("AUDIO", "speech.wav missing");
        return;
    }

    logMsg("AUDIO", "Playing speech.wav");

    if (file.size() <= 44)
    {
        logMsg("AUDIO", "Invalid WAV file");
        file.close();
        return;
    }

    file.seek(44);

    uint8_t buffer[1024];

    while (file.available())
    {
        int len = file.read(buffer, sizeof(buffer));

        if (len <= 0)
            break;

        int16_t* samples = (int16_t*)buffer;
        int sampleCount = len / 2;

        for (int i = 0; i < sampleCount; i++)
        {
            int32_t amplified = (int32_t)samples[i] * 1.5;

            if (amplified > 32767)
                amplified = 32767;

            if (amplified < -32768)
                amplified = -32768;

            samples[i] = (int16_t)amplified;
        }

        speakerI2S.write(buffer, len);
    }

    file.close();

    logMsg("AUDIO", "Playback complete");
}

void initAudio()
{
    logMsg("AUDIO", "Initializing speaker...");

    speakerI2S.setPins(
        I2S_BCLK,
        I2S_LRCK,
        I2S_DOUT
    );

    if (!speakerI2S.begin(
            I2S_MODE_STD,
            SAMPLE_RATE,
            I2S_DATA_BIT_WIDTH_16BIT,
            I2S_SLOT_MODE_MONO))
    {
        logMsg("AUDIO", "I2S initialization FAILED");
        return;
    }

    logMsg("AUDIO", "I2S Ready");
}


File uploadFile;
void initMicrophone()
{
    logMsg("MIC", "Initializing onboard microphone...");

    micI2S.setPinsPdmRx(
        MIC_PDM_CLK,
        MIC_PDM_DATA
    );

    if (!micI2S.begin(
            I2S_MODE_PDM_RX,
            SAMPLE_RATE,
            I2S_DATA_BIT_WIDTH_16BIT,
            I2S_SLOT_MODE_MONO))
    {
        logMsg("MIC", "PDM microphone initialization FAILED");
        return;
    }

    logMsg("MIC", "PDM microphone Ready");
}
void updateRecognitionButton()
{
    bool currentReading = digitalRead(BUTTON_GPIO);

    // Detect a change in the physical button
    if (currentReading != lastButtonReading)
    {
        lastButtonChangeTime = millis();
        lastButtonReading = currentReading;
    }

    // Wait for the signal to remain stable
    if ((millis() - lastButtonChangeTime) >= BUTTON_DEBOUNCE_MS)
    {
        if (currentReading != stableButtonState)
        {
            stableButtonState = currentReading;

            // Button pressed
            if (stableButtonState == LOW)
            {
                buttonEvent = true;

                logMsg(
                    "BUTTON",
                    "Recognition button pressed"
                );
            }
        }
    }
}
// ─── Onboard microphone recording — deadline-bounded (never hangs),
// with digital gain applied for better distance pickup. ───
void handleRecordAudio()
{
    logMsg("MIC", "Recording voice...");

    const uint32_t RECORD_SECONDS  = 2;
    const uint32_t SAMPLE_COUNT    = SAMPLE_RATE * RECORD_SECONDS;
    const uint32_t DATA_BYTES      = SAMPLE_COUNT * sizeof(int16_t);
    const uint32_t WAV_HEADER_SIZE = 44;
    const uint32_t TOTAL_SIZE      = WAV_HEADER_SIZE + DATA_BYTES;

    uint8_t *wavBuffer = (uint8_t*) malloc(TOTAL_SIZE);
    if (!wavBuffer)
    {
        logMsg("MIC", "Buffer allocation failed");
        server.send(500, "text/plain", "Memory allocation failed");
        return;
    }

    // Build WAV header
    memcpy(wavBuffer, "RIFF", 4);
    uint32_t chunkSize = TOTAL_SIZE - 8;
    memcpy(wavBuffer + 4, &chunkSize, 4);
    memcpy(wavBuffer + 8, "WAVE", 4);
    memcpy(wavBuffer + 12, "fmt ", 4);
    uint32_t subchunk1Size = 16;
    memcpy(wavBuffer + 16, &subchunk1Size, 4);
    uint16_t audioFormat = 1;
    memcpy(wavBuffer + 20, &audioFormat, 2);
    uint16_t numChannels = 1;
    memcpy(wavBuffer + 22, &numChannels, 2);
    uint32_t sampleRate = SAMPLE_RATE;
    memcpy(wavBuffer + 24, &sampleRate, 4);
    uint32_t byteRate = SAMPLE_RATE * numChannels * 2;
    memcpy(wavBuffer + 28, &byteRate, 4);
    uint16_t blockAlign = numChannels * 2;
    memcpy(wavBuffer + 32, &blockAlign, 2);
    uint16_t bitsPerSample = 16;
    memcpy(wavBuffer + 34, &bitsPerSample, 2);
    memcpy(wavBuffer + 36, "data", 4);
    memcpy(wavBuffer + 40, &DATA_BYTES, 4);

    // Record with a hard deadline — this can never hang indefinitely,
    // which is what previously crashed the board and blocked every
    // other request.
    uint8_t *dataPtr = wavBuffer + WAV_HEADER_SIZE;
    size_t bytesRead = 0;
    unsigned long deadline = millis() + (RECORD_SECONDS * 1000UL) + 1500;

    while (bytesRead < DATA_BYTES && millis() < deadline)
    {
        size_t chunk = micI2S.readBytes((char*)(dataPtr + bytesRead), DATA_BYTES - bytesRead);
        if (chunk > 0)
        {
            bytesRead += chunk;
        }
        else
        {
            delay(1);
        }
    }

    if (bytesRead == 0)
    {
        logMsg("MIC", "No audio captured — check microphone wiring/init");
        free(wavBuffer);
        server.send(500, "text/plain", "Microphone recording failed");
        return;
    }

    if (bytesRead < DATA_BYTES)
    {
        logMsg("MIC", "Recording incomplete — deadline reached, sending partial audio");
        uint32_t actualDataBytes = bytesRead;
        uint32_t actualChunkSize = WAV_HEADER_SIZE - 8 + actualDataBytes;
        memcpy(wavBuffer + 4, &actualChunkSize, 4);
        memcpy(wavBuffer + 40, &actualDataBytes, 4);
    }

    // Apply digital gain for better distance pickup. See MIC_GAIN
    // comment near the top of the file for tuning guidance.
    int16_t* samples = (int16_t*)dataPtr;
    size_t sampleCount = bytesRead / 2;

    for (size_t i = 0; i < sampleCount; i++)
    {
        int32_t amplified = (int32_t)(samples[i] * MIC_GAIN);

        if (amplified > 32767)
            amplified = 32767;

        if (amplified < -32768)
            amplified = -32768;

        samples[i] = (int16_t)amplified;
    }

    size_t totalSend = WAV_HEADER_SIZE + bytesRead;

    logMsg("MIC", "Recording complete: " + String(totalSend) + " bytes (gain applied: " + String(MIC_GAIN) + "x)");

    server.setContentLength(totalSend);
    server.send(200, "audio/wav", "");
    server.client().write(wavBuffer, totalSend);

    free(wavBuffer);

    logMsg("MIC", "Audio sent to Python");
}

void handleUploadSpeech()
{
    HTTPUpload &upload = server.upload();

    switch(upload.status)
    {
        case UPLOAD_FILE_START:

            logMsg("AUDIO", "Receiving speech.wav");

            if(!sdReady)
            {
                logMsg("AUDIO", "SD card unavailable");
                break;
            }

            if(SD.exists("/speech.wav"))
                SD.remove("/speech.wav");

            uploadFile = SD.open("/speech.wav", FILE_WRITE);

            if(!uploadFile)
            {
                logMsg("AUDIO", "Cannot create speech.wav");
            }

            break;


        case UPLOAD_FILE_WRITE:

            if(uploadFile)
            {
                uploadFile.write(
                    upload.buf,
                    upload.currentSize
                );
            }

            break;


        case UPLOAD_FILE_END:

            if(uploadFile)
            {
                uploadFile.close();
            }

            logMsg("AUDIO", "speech.wav saved");

            speechReady = true;

            break;


        case UPLOAD_FILE_ABORTED:

            if(uploadFile)
            {
                uploadFile.close();
            }

            logMsg("AUDIO", "Upload aborted");

            break;
    }
}

void setup()
{
    Serial.begin(115200);

    unsigned long t = millis();

    while (!Serial && millis() - t < 5000)
    {
        delay(10);
    }

    logMsg(
        "ECHO",
        "Starting — BUILD v13-psram-camera-config-fix"
    );

    // =====================================================
    // SD CARD
    // =====================================================

    sdReady = initSDCard();

    if (!sdReady)
    {
        logMsg(
            "SD",
            "WARNING: running without SD card"
        );
    }

    // =====================================================
    // CAMERA CONFIGURATION
    // =====================================================

    // FIX: zero-initialize the whole struct first. Previously only
    // some fields were assigned, so unset fields (e.g. fb_location,
    // sccb_i2c_port) held garbage stack values. That, combined with
    // PSRAM being disabled in the board menu, is what produced the
    // "frame buffer malloc failed" crash at boot.
    camera_config_t config = {};

    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer   = LEDC_TIMER_0;

    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;

    config.pin_xclk  = XCLK_GPIO_NUM;
    config.pin_pclk  = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href  = HREF_GPIO_NUM;

    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;

    config.pin_pwdn  = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;

    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;

    // FIX: explicitly tell the driver where to allocate the frame
    // buffer. Without this, on some cores it can default to internal
    // DRAM even when PSRAM is present, which is too small for VGA JPEG
    // frames and causes cam_dma_config() to fail.
    // NOTE: this only works if Tools > PSRAM is set to "OPI PSRAM" in
    // the Arduino IDE — if it's left "Disabled", psramFound() below
    // returns false regardless of what the chip physically has.
    config.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;

    if (psramFound())
    {
        config.frame_size   = FRAMESIZE_VGA;
        config.jpeg_quality = 15;
        config.fb_count     = 1;
    }
    else
    {
        config.frame_size   = FRAMESIZE_VGA;
        config.jpeg_quality = 18;
        config.fb_count     = 1;
    }

    config.grab_mode = CAMERA_GRAB_LATEST;

    esp_err_t err = esp_camera_init(&config);

    if (err != ESP_OK)
    {
        logMsg(
            "CAMERA",
            "Initialization FAILED"
        );

        Serial.printf(
            "Camera Error : 0x%x\n",
            err
        );

        if (!psramFound())
        {
            logMsg(
                "CAMERA",
                "PSRAM not detected by firmware — check Tools > PSRAM is set to \"OPI PSRAM\", not \"Disabled\", then re-flash"
            );
        }

        setupWiFiServer();

        while (true)
        {
            server.handleClient();
            delay(5);
        }
    }

    if (psramFound())
    {
        logMsg(
            "CAMERA",
            "Initialized (VGA + PSRAM)"
        );
    }
    else
    {
        logMsg(
            "CAMERA",
            "Initialized (VGA)"
        );
    }

    tuneCamera();

    camera_fb_t *testFrame = esp_camera_fb_get();

    if (testFrame == nullptr)
    {
        logMsg(
            "CAMERA",
            "WARNING: init succeeded but test frame capture FAILED"
        );

        logMsg(
            "CAMERA",
            "Check the camera ribbon cable connector — it may be loose"
        );
    }
    else
    {
        logMsg(
            "CAMERA",
            "Test frame captured OK: " +
            String(testFrame->len) +
            " bytes"
        );

        esp_camera_fb_return(testFrame);
    }

    logMsg(
        "CAMERA",
        "Ready"
    );

    // =====================================================
    // AUDIO — SPEAKER + ONBOARD MICROPHONE
    // =====================================================

    initAudio();

    // RE-ENABLED — was disabled earlier due to a hang bug,
    // now fixed with the deadline-bounded recording loop.
    initMicrophone();

    // =====================================================
    // PHYSICAL RECOGNITION BUTTON
    // =====================================================

    pinMode(BUTTON_GPIO, INPUT_PULLUP);

    lastButtonReading = digitalRead(BUTTON_GPIO);
    stableButtonState = lastButtonReading;

    logMsg(
        "BUTTON",
        "Recognition button ready on GPIO44"
    );

    // =====================================================
    // WIFI SERVER
    // =====================================================

    setupWiFiServer();

    // =====================================================
    // FINAL STATUS
    // =====================================================

    if (sdReady)
    {
        logMsg(
            "ECHO",
            "Ready — SD OK"
        );
    }
    else
    {
        logMsg(
            "ECHO",
            "Ready — SD FAIL"
        );
    }
}
void loop()
{
    updateRecognitionButton();

    server.handleClient();

    if (speechReady)
{
    speechReady = false;

    logMsg("AUDIO", "Starting speech playback");

    playWavFromSD();

    if (sdReady && SD.exists("/speech.wav"))
    {
        if (SD.remove("/speech.wav"))
        {
            logMsg("AUDIO", "Temporary speech.wav removed");
        }
        else
        {
            logMsg("AUDIO", "Failed to remove speech.wav");
        }
    }

    logMsg("AUDIO", "Speech playback finished");
}

    static unsigned long last = 0;

    if (millis() - last > 3000)
    {
        last = millis();

        Serial.println("Loop running...");
    }

    delay(1);
}
