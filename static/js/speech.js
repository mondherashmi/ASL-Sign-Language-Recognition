// ==========================================
// ASL TEXT-TO-SPEECH
// ==========================================

let speech = window.speechSynthesis;

function speakText() {
    const textElement = document.getElementById("recognizedText");

    if (!textElement) {
        alert("Text area not found.");
        return;
    }

    const text = textElement.value.trim();

    if (text === "") {
        alert("There is no text to speak.");
        return;
    }

    speech.cancel();

    const utterance = new SpeechSynthesisUtterance(text);

    utterance.lang = "en-US";
    utterance.rate = 0.9;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    utterance.onstart = function () {
        const status = document.getElementById("speechStatus");

        if (status) {
            status.innerText = "🔊 Speaking...";
        }
    };

    utterance.onend = function () {
        const status = document.getElementById("speechStatus");

        if (status) {
            status.innerText = "✓ Speech completed";
        }
    };

    utterance.onerror = function () {
        const status = document.getElementById("speechStatus");

        if (status) {
            status.innerText = "⚠ Speech error";
        }
    };

    speech.speak(utterance);
}

function stopSpeech() {
    speech.cancel();

    const status = document.getElementById("speechStatus");

    if (status) {
        status.innerText = "⏹ Speech stopped";
    }
}

function clearText() {
    const textElement = document.getElementById("recognizedText");

    if (textElement) {
        textElement.value = "";
    }

    speech.cancel();

    const status = document.getElementById("speechStatus");

    if (status) {
        status.innerText = "Text cleared";
    }
}