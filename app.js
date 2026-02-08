(function () {
  'use strict';

  const VIDEO_ID = 'video';
  const CANVAS_ID = 'output';
  const STATUS_ID = 'status';
  const GESTURE_FEEDBACK_ID = 'gestureFeedback';
  const WEBHOOK_ON_ID = 'webhookOn';
  const WEBHOOK_OFF_ID = 'webhookOff';
  const SAVE_BTN_ID = 'saveUrls';
  const SAVE_MSG_ID = 'saveMessage';

  const HOLD_MS = 1000;
  const COOLDOWN_MS = 2500;

  const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

  let handLandmarker = null;
  let video = null;
  let canvas = null;
  let ctx = null;
  let lastVideoTime = -1;
  let animationId = null;
  let gestureStartTime = null;
  let lastGesture = null;
  let cooldownUntil = 0;

  const state = {
    webhookOn: '',
    webhookOff: ''
  };

  function $(id) { return document.getElementById(id); }

  const DEFAULT_ON_URL = 'http://192.168.0.22/on';
  const DEFAULT_OFF_URL = 'http://192.168.0.22/off';

  function isLocalhost(url) {
    if (!url) return true;
    try {
      const u = new URL(url);
      return u.hostname === 'localhost' || u.hostname === '127.0.0.1';
    } catch (e) { return true; }
  }

  function loadPrefs() {
    try {
      const raw = localStorage.getItem('handLightWebhooks');
      if (raw) {
        const p = JSON.parse(raw);
        state.webhookOn = p.webhookOn || '';
        state.webhookOff = p.webhookOff || '';
        if (isLocalhost(state.webhookOn)) state.webhookOn = DEFAULT_ON_URL;
        if (isLocalhost(state.webhookOff)) state.webhookOff = DEFAULT_OFF_URL;
        if (state.webhookOn === DEFAULT_ON_URL || state.webhookOff === DEFAULT_OFF_URL) {
          localStorage.setItem('handLightWebhooks', JSON.stringify({
            webhookOn: state.webhookOn,
            webhookOff: state.webhookOff
          }));
        }
      }
    } catch (e) {}
    state.webhookOn = state.webhookOn || DEFAULT_ON_URL;
    state.webhookOff = state.webhookOff || DEFAULT_OFF_URL;
    const onInput = $(WEBHOOK_ON_ID);
    const offInput = $(WEBHOOK_OFF_ID);
    if (onInput) onInput.value = state.webhookOn;
    if (offInput) offInput.value = state.webhookOff;
  }

  function savePrefs() {
    state.webhookOn = ($(WEBHOOK_ON_ID) || {}).value?.trim() || '';
    state.webhookOff = ($(WEBHOOK_OFF_ID) || {}).value?.trim() || '';
    localStorage.setItem('handLightWebhooks', JSON.stringify({
      webhookOn: state.webhookOn,
      webhookOff: state.webhookOff
    }));
  }

  function setStatus(text) {
    const el = $(STATUS_ID);
    if (el) el.textContent = text;
  }

  function setGestureFeedback(text, className) {
    const el = $(GESTURE_FEEDBACK_ID);
    if (!el) return;
    el.textContent = text;
    el.className = 'gesture-feedback ' + (className || '');
  }

  function dist(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  function isThumbsUp(landmarks) {
    if (!landmarks || landmarks.length < 9) return false;
    const wrist = landmarks[0];
    const thumbTip = landmarks[4];
    const thumbIP = landmarks[3];
    const indexTip = landmarks[8];
    const indexPIP = landmarks[6];
    const thumbExtended = thumbTip.y < thumbIP.y && dist(thumbTip, thumbIP) > 0.05;
    const indexCurled = indexTip.y > indexPIP.y;
    const thumbAboveWrist = thumbTip.y < wrist.y;
    return thumbExtended && indexCurled && thumbAboveWrist;
  }

  function isFist(landmarks) {
    if (!landmarks || landmarks.length < 21) return false;
    const wrist = landmarks[0];
    const tips = [landmarks[8], landmarks[12], landmarks[16], landmarks[20]];
    const palmCenter = {
      x: (landmarks[0].x + landmarks[5].x + landmarks[9].x) / 3,
      y: (landmarks[0].y + landmarks[5].y + landmarks[9].y) / 3
    };
    const avgDist = tips.reduce((s, t) => s + dist(t, palmCenter), 0) / 4;
    return avgDist < 0.12;
  }

  // Pinky up: pinky extended, other fingers curled
  function isPinkyUp(landmarks) {
    if (!landmarks || landmarks.length < 21) return false;
    const pinkyTip = landmarks[20];
    const pinkyPIP = landmarks[18];
    const indexTip = landmarks[8];
    const indexPIP = landmarks[6];
    const middleTip = landmarks[12];
    const middlePIP = landmarks[10];
    const ringTip = landmarks[16];
    const ringPIP = landmarks[14];
    const pinkyExtended = pinkyTip.y < pinkyPIP.y && dist(pinkyTip, pinkyPIP) > 0.05;
    const indexCurled = indexTip.y > indexPIP.y;
    const middleCurled = middleTip.y > middlePIP.y;
    const ringCurled = ringTip.y > ringPIP.y;
    return pinkyExtended && indexCurled && middleCurled && ringCurled;
  }

  // Peace sign: index and middle extended, others curled
  function isPeaceSign(landmarks) {
    if (!landmarks || landmarks.length < 21) return false;
    const indexTip = landmarks[8];
    const indexPIP = landmarks[6];
    const middleTip = landmarks[12];
    const middlePIP = landmarks[10];
    const ringTip = landmarks[16];
    const ringPIP = landmarks[14];
    const pinkyTip = landmarks[20];
    const pinkyPIP = landmarks[18];
    const indexExtended = indexTip.y < indexPIP.y && dist(indexTip, indexPIP) > 0.05;
    const middleExtended = middleTip.y < middlePIP.y && dist(middleTip, middlePIP) > 0.05;
    const ringCurled = ringTip.y > ringPIP.y;
    const pinkyCurled = pinkyTip.y > pinkyPIP.y;
    return indexExtended && middleExtended && ringCurled && pinkyCurled;
  }

  function getLandmarksFromResult(result) {
    if (!result?.landmarks?.length) return null;
    return result.landmarks[0];
  }

  function detectGesture(result) {
    const landmarks = getLandmarksFromResult(result);
    if (!landmarks) return null;
    if (isPinkyUp(landmarks)) return 'on';
    if (isPeaceSign(landmarks)) return 'off';
    return null;
  }

  function sendWebhook(url, label) {
    if (!url) return;
    setGestureFeedback('Sending ' + label + '…', 'sending');
    fetch(url, { method: 'GET' })
      .then(function (res) {
        if (res.ok) {
          setGestureFeedback('Sent: ' + label, 'sent');
        } else {
          setGestureFeedback('Relay returned ' + res.status, 'error');
        }
        setTimeout(function () { setGestureFeedback('', ''); }, 2000);
      })
      .catch(function (err) {
        setGestureFeedback('Can\'t reach relay. Same WiFi? Check IP.', 'error');
        console.warn('Webhook error:', err);
      });
  }

  function triggerAction(gesture) {
    const now = Date.now();
    if (now < cooldownUntil) return;
    cooldownUntil = now + COOLDOWN_MS;
    if (gesture === 'on') {
      if (state.webhookOn) sendWebhook(state.webhookOn, 'Light ON');
      else setGestureFeedback('Set Light ON URL and click Save URLs', 'error');
    } else if (gesture === 'off') {
      if (state.webhookOff) sendWebhook(state.webhookOff, 'Light OFF');
      else setGestureFeedback('Set Light OFF URL and click Save URLs', 'error');
    }
  }

  function drawLandmarks(result) {
    if (!ctx || !result?.landmarks?.length) return;
    const landmarks = result.landmarks[0];
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = 'rgba(0, 200, 100, 0.6)';
    landmarks.forEach(function (lm) {
      ctx.beginPath();
      ctx.arc(lm.x * width, lm.y * height, 4, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function renderLoop() {
    if (!video || !handLandmarker || video.readyState < 2) {
      animationId = requestAnimationFrame(renderLoop);
      return;
    }
    const now = performance.now() / 1000;
    if (video.currentTime !== lastVideoTime) {
      const result = handLandmarker.detectForVideo(video, now);
      drawLandmarks(result);
      const gesture = detectGesture(result);
      if (gesture) {
        if (gesture === lastGesture) {
          if (!gestureStartTime) gestureStartTime = Date.now();
          const held = Date.now() - gestureStartTime;
          if (held >= HOLD_MS) {
            triggerAction(gesture);
            gestureStartTime = null;
          } else {
            setGestureFeedback('Hold ' + (gesture === 'on' ? 'pinky up' : 'peace sign') + '… ' + Math.ceil((HOLD_MS - held) / 1000) + 's', 'holding');
          }
        } else {
          gestureStartTime = Date.now();
        }
        lastGesture = gesture;
      } else {
        lastGesture = null;
        gestureStartTime = null;
        setGestureFeedback('', '');
      }
      lastVideoTime = video.currentTime;
    }
    animationId = requestAnimationFrame(renderLoop);
  }

  async function init() {
    video = $(VIDEO_ID);
    canvas = $(CANVAS_ID);
    if (!video || !canvas) return;
    ctx = canvas.getContext('2d');

    loadPrefs();

    setStatus('Loading MediaPipe…');
    let HandLandmarker, FilesetResolver;
    try {
      const mp = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
      HandLandmarker = mp.HandLandmarker;
      FilesetResolver = mp.FilesetResolver;
    } catch (e) {
      setStatus('MediaPipe load failed: ' + (e.message || e));
      console.error(e);
      return;
    }

    const vision = await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
    );
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODEL_URL },
      numHands: 1,
      runningMode: 'video'
    });

    setStatus('Starting camera…');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 640, height: 480 } });
      video.srcObject = stream;
      await video.play();
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      setStatus('Pinky up = ON · Peace sign = OFF');
      renderLoop();
    } catch (e) {
      setStatus('Camera error: ' + (e.message || 'denied'));
      console.error(e);
    }
  }

  $(SAVE_BTN_ID)?.addEventListener('click', function () {
    savePrefs();
    const msg = $(SAVE_MSG_ID);
    if (msg) {
      msg.textContent = 'URLs saved.';
      msg.classList.add('visible');
      setTimeout(function () { msg.classList.remove('visible'); }, 2000);
    }
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
