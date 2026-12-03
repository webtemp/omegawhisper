import { useState, useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { getVersion } from "@tauri-apps/api/app";
import { Settings, X, Download, Loader2, Trash2, Zap, Target, ChevronDown, ChevronUp } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { handOverBrowserSettings } from "@/lib/browser-settings";
import { DEFAULT_VISUALISATION, VISUALISATIONS } from "@/components/visualisations";
import { boostToSlider, sliderToBoost, SLIDER_STEPS } from "@/lib/boost-slider";
import { LANGUAGES } from "@/lib/languages";

interface AudioDevice {
  name: string;
  label: string;
  is_default: boolean;
}

interface ModelInfo {
  id: string;
  name: string;
  description: string;
  engine_type: string;
  total_size_bytes: number;
  accuracy_score: number;
  speed_score: number;
  status: string;
}

// What differs between the systems. Rust answers once; the wording follows.
interface PlatformInfo {
  os: string;
  shortcut_set_by_system: boolean;
  whisper_gpu: string;
  onnx_gpu: string;
}

interface ModelDownloadProgress {
  model_id: string;
  file: string;
  progress: number;
  total_files: number;
  current_file: number;
  bytes_downloaded: number;
  total_bytes: number;
}

// Everything Rust has saved. This window shows it and changes it; it does not
// keep its own copy.
interface Settings {
  active_local_model_id: string | null;
  selected_microphone: string | null;
  mic_boost: number;
  visualisation: string;
  language: string;
  pause_shortening: boolean;
  pause_cutoff_ms: number;
  pause_protect_opening: boolean;
  pause_opening_ms: number;
  live_typing: boolean;
  live_pause_ms: number;
  silence_stop: boolean;
  silence_stop_ms: number;
  auto_resume: boolean;
  auto_resume_ms: number;
  auto_enter: boolean;
  tidy_sentence_ends: boolean;
  onnx_gpu: boolean;
  whisper_gpu: boolean;
}

// The models one graphics-card switch decides for. The ones already on this
// machine are brighter: those are the ones the switch changes anything for today.
function ModelsAffected({ models }: { models: ModelInfo[] }) {
  if (models.length === 0) return null;
  return (
    <p className="text-xs text-white/30 mt-1">
      Affects:{" "}
      {models.map((model, index) => (
        <span key={model.id}>
          {index > 0 && ", "}
          <span
            className={model.status === "downloaded" ? "text-white/60" : undefined}
            title={model.status === "downloaded" ? "Downloaded" : "Not downloaded"}
          >
            {model.name}
          </span>
        </span>
      ))}
    </p>
  );
}

export function SettingsPage() {
  // App version
  const [appVersion, setAppVersion] = useState<string>("");

  // Audio device state
  const [audioDevices, setAudioDevices] = useState<AudioDevice[]>([]);
  // The microphone by name. null means whichever one the system has set.
  const [microphone, setMicrophone] = useState<string | null>(null);
  const [deviceError, setDeviceError] = useState<string | null>(null);
  // Multiplies the microphone before the speech check. 1 is off.
  const [micBoost, setMicBoost] = useState(1);
  // How the indicator draws the sound while you speak.
  const [viz, setViz] = useState(DEFAULT_VISUALISATION);
  // The language spoken. "auto" lets the model decide from the first words.
  const [language, setLanguage] = useState("auto");

  // Nothing is saved until the saved settings are on screen. Without this the
  // empty starting values below would be written over the real ones.
  const [loaded, setLoaded] = useState(false);

  // Multi-model state
  const [availableModels, setAvailableModels] = useState<ModelInfo[]>([]);
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const [downloadingModels, setDownloadingModels] = useState<Set<string>>(new Set());
  const [downloadProgress, setDownloadProgress] = useState<Record<string, ModelDownloadProgress>>({});
  const [modelError, setModelError] = useState<string | null>(null);

  // The debug line. Read on its own below because the tray menu sets it too.
  const [showDebugStats, setShowDebugStats] = useState(false);

  // Start when the computer starts. Read on its own too: the system holds it,
  // not the settings file, and the user can switch it off in System Settings.
  const [startAtLogin, setStartAtLogin] = useState(false);
  const [startAtLoginError, setStartAtLoginError] = useState<string | null>(null);

  // Which of the two runtimes may use the GPU. Two switches, not one: Whisper
  // is much faster on the GPU and the others are slower on it.
  const [onnxGpu, setOnnxGpu] = useState(false);
  const [whisperGpu, setWhisperGpu] = useState(true);

  // Split the model list the same way the two switches are split: Whisper runs
  // on whisper.cpp, everything else on ONNX Runtime.
  const whisperModels = availableModels.filter((m) => m.engine_type === "whisper");
  const onnxModels = availableModels.filter((m) => m.engine_type !== "whisper");

  // Shorten long pauses before the model reads the recording. The two lengths
  // are kept as text while being typed, so a half-typed number is not saved.
  const [pauseShortening, setPauseShortening] = useState(true);
  const [pauseCutoffMs, setPauseCutoffMs] = useState("2200");
  const [pauseProtectOpening, setPauseProtectOpening] = useState(true);
  const [pauseOpeningMs, setPauseOpeningMs] = useState("1500");
  // Type each sentence as it ends, and end the recording on silence.
  const [liveTyping, setLiveTyping] = useState(true);
  const [livePauseMs, setLivePauseMs] = useState("700");
  const [silenceStop, setSilenceStop] = useState(true);
  const [silenceStopMs, setSilenceStopMs] = useState("3500");
  const [autoResume, setAutoResume] = useState(false);
  const [autoResumeMs, setAutoResumeMs] = useState("6000");
  const [autoEnter, setAutoEnter] = useState(false);
  const [tidyEnds, setTidyEnds] = useState(true);

  // The dictation key. Rust owns it: it has to be registered at startup, long
  // before this window exists.
  const [shortcut, setShortcut] = useState("F3");
  const [capturing, setCapturing] = useState(false);
  const [shortcutError, setShortcutError] = useState<string | null>(null);

  // On Wayland the desktop holds the key and its own settings change it, so
  // this window shows the key and opens that page instead of capturing one.
  const [platform, setPlatform] = useState<PlatformInfo>({
    os: "macos",
    shortcut_set_by_system: false,
    whisper_gpu: "Metal",
    onnx_gpu: "CoreML",
  });
  const where = platform.os === "macos" ? "menu bar" : "system tray";
  const [showAllModels, setShowAllModels] = useState(false);

  // Disable right-click context menu
  useEffect(() => {
    const handleContextMenu = (e: MouseEvent) => e.preventDefault();
    document.addEventListener("contextmenu", handleContextMenu);
    return () => document.removeEventListener("contextmenu", handleContextMenu);
  }, []);

  // Hand the old browser-held settings to Rust before reading anything, so
  // what appears here is what Rust will use. Rust ignores the second attempt.
  useEffect(() => {
    (async () => {
      try {
        await handOverBrowserSettings();
      } catch (err) {
        console.error("Could not hand the old settings to Rust:", err);
      }
      try {
        const saved = await invoke<Settings>("get_settings");
        setActiveModelId(saved.active_local_model_id);
        setMicrophone(saved.selected_microphone);
        setMicBoost(saved.mic_boost);
        setViz(saved.visualisation);
        setLanguage(saved.language);
        setOnnxGpu(saved.onnx_gpu);
        setWhisperGpu(saved.whisper_gpu);
        setPauseShortening(saved.pause_shortening);
        setPauseCutoffMs(String(saved.pause_cutoff_ms));
        setPauseProtectOpening(saved.pause_protect_opening);
        setPauseOpeningMs(String(saved.pause_opening_ms));
        setLiveTyping(saved.live_typing);
        setLivePauseMs(String(saved.live_pause_ms));
        setSilenceStop(saved.silence_stop);
        setSilenceStopMs(String(saved.silence_stop_ms));
        setAutoResume(saved.auto_resume);
        setAutoResumeMs(String(saved.auto_resume_ms));
        setAutoEnter(saved.auto_enter);
        setTidyEnds(saved.tidy_sentence_ends);
      } catch (err) {
        console.error("Could not read the saved settings:", err);
      }
      setLoaded(true);
    })();
  }, []);

  // Save the chosen microphone
  useEffect(() => {
    if (!loaded) return;
    invoke("set_selected_device", { name: microphone });
  }, [loaded, microphone]);

  // Load available models on mount and when provider changes to local
  useEffect(() => {
    const loadModels = async () => {
      try {
        const models = await invoke<ModelInfo[]>("list_available_models");
        setAvailableModels(models);

        // The saved model may have been deleted since; fall back to one that
        // is still on disk rather than leaving the app with nothing to run.
        const active = await invoke<string | null>("get_active_model");
        const stillHere = models.find(m => m.id === active && m.status === "downloaded");
        if (stillHere) {
          setActiveModelId(stillHere.id);
        } else {
          const firstDownloaded = models.find(m => m.status === "downloaded");
          if (firstDownloaded) {
            setActiveModelId(firstDownloaded.id);
            invoke("set_active_model", { modelId: firstDownloaded.id });
          }
        }
      } catch (err) {
        console.error("Failed to load models:", err);
      }
    };
    if (loaded) {
      loadModels();
    }
  }, [loaded]);

  // Listen for model download progress events
  useEffect(() => {
    const unlisten = listen<ModelDownloadProgress>("model-download-progress", (event) => {
      setDownloadProgress(prev => ({
        ...prev,
        [event.payload.model_id]: event.payload
      }));

      // If download is complete (all files at 100%), refresh model list
      if (event.payload.progress >= 100 && event.payload.current_file === event.payload.total_files) {
        setTimeout(async () => {
          const models = await invoke<ModelInfo[]>("list_available_models");
          setAvailableModels(models);
          setDownloadingModels(prev => {
            const next = new Set(prev);
            next.delete(event.payload.model_id);
            return next;
          });
        }, 500);
      }
    });
    return () => {
      unlisten.then((fn) => fn());
    };
  }, []);

  // Read the key, then follow it: on Wayland the desktop answers a moment
  // after this window opens, and can change it at any time.
  useEffect(() => {
    invoke<PlatformInfo>("get_platform").then(setPlatform).catch(() => {});
    const load = () =>
      invoke<string>("get_shortcut").then(setShortcut).catch(() => {});
    load();
    const unlisten = listen("shortcut-changed", load);
    return () => {
      unlisten.then((fn) => fn()).catch(() => {});
    };
  }, []);

  // The tray menu changes it too.
  useEffect(() => {
    const unlisten = listen<string>("language-changed", (event) => setLanguage(event.payload));
    return () => {
      unlisten.then((fn) => fn()).catch(() => {});
    };
  }, []);

  const openShortcutSettings = () => {
    setShortcutError(null);
    invoke("open_shortcut_settings").catch((err) => setShortcutError(String(err)));
  };

  // While capturing, the next key combination becomes the new shortcut. Written
  // the way Tauri parses it: "CommandOrControl+Shift+D".
  useEffect(() => {
    if (!capturing) return;

    const onKeyDown = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();

      if (e.key === "Escape") {
        setCapturing(false);
        return;
      }

      // A modifier on its own is not a shortcut, so keep waiting for a real key.
      if (["Control", "Shift", "Alt", "Meta"].includes(e.key)) return;

      const parts: string[] = [];
      if (e.metaKey) parts.push("CommandOrControl");
      if (e.ctrlKey && !e.metaKey) parts.push("Control");
      if (e.altKey) parts.push("Alt");
      if (e.shiftKey) parts.push("Shift");

      // e.code is the physical key, so the combination does not change with the
      // keyboard layout. KeyA -> A, Digit1 -> 1, F3 -> F3.
      const code = e.code
        .replace(/^Key/, "")
        .replace(/^Digit/, "")
        .replace(/^Numpad/, "Num");
      parts.push(code);
      const accelerator = parts.join("+");

      setCapturing(false);
      setShortcutError(null);
      invoke("set_shortcut", { accelerator })
        .then(() => setShortcut(accelerator))
        .catch((err) => setShortcutError(String(err)));
    };

    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [capturing]);

  // Read the current setting, then follow it if the tray changes it.
  useEffect(() => {
    invoke<boolean>("get_debug_stats").then(setShowDebugStats).catch(() => {});
    const unlisten = listen<boolean>("debug-stats-changed", (event) =>
      setShowDebugStats(event.payload)
    );
    return () => {
      unlisten.then((fn) => fn()).catch(() => {});
    };
  }, []);

  // Ask the system, every time this window opens, whether the app is set to
  // start at login.
  useEffect(() => {
    invoke<boolean>("get_start_at_login")
      .then(setStartAtLogin)
      .catch((err) => setStartAtLoginError(String(err)));
  }, []);

  // The switch shows what the system says. Move it only once the system has
  // agreed, so a failure leaves it where it really is instead of lying.
  const toggleStartAtLogin = async () => {
    const next = !startAtLogin;
    setStartAtLoginError(null);
    try {
      await invoke("set_start_at_login", { enabled: next });
      setStartAtLogin(next);
    } catch (err) {
      setStartAtLoginError(
        `Could not ${next ? "turn this on" : "turn this off"}: ${err}`
      );
    }
  };

  // Load audio devices and app version
  useEffect(() => {
    const loadDevices = async () => {
      try {
        setAudioDevices(await invoke<AudioDevice[]>("list_audio_devices"));
        setDeviceError(null);
      } catch (err) {
        setDeviceError(String(err));
      }
    };
    const loadVersion = async () => {
      try {
        const version = await getVersion();
        setAppVersion(version);
      } catch (err) {
        console.error("Failed to get app version:", err);
      }
    };
    loadDevices();
    loadVersion();
  }, []);

  const handleClose = () => {
    getCurrentWindow().close();
  };

  const handleDrag = () => getCurrentWindow().startDragging();

  const handleDownloadModel = async (modelId: string) => {
    setDownloadingModels(prev => new Set(prev).add(modelId));
    setModelError(null);
    try {
      await invoke("download_model", { modelId });
      // Refresh models list after download
      const models = await invoke<ModelInfo[]>("list_available_models");
      setAvailableModels(models);

      // Auto-select this model if none selected
      if (!activeModelId) {
        setActiveModelId(modelId);
        invoke("set_active_model", { modelId });
      }
    } catch (err) {
      console.error("Failed to download model:", err);
      setModelError(String(err));
    } finally {
      setDownloadingModels(prev => {
        const next = new Set(prev);
        next.delete(modelId);
        return next;
      });
    }
  };

  const handleDeleteModel = async (modelId: string) => {
    try {
      await invoke("delete_model", { modelId });
      // Refresh models list
      const models = await invoke<ModelInfo[]>("list_available_models");
      setAvailableModels(models);

      // If this was the active model, select another
      if (activeModelId === modelId) {
        const nextDownloaded = models.find(m => m.status === "downloaded" && m.id !== modelId);
        if (nextDownloaded) {
          setActiveModelId(nextDownloaded.id);
          invoke("set_active_model", { modelId: nextDownloaded.id });
        } else {
          setActiveModelId(null);
        }
      }
    } catch (err) {
      console.error("Failed to delete model:", err);
      setModelError(String(err));
    }
  };

  const handleSelectModel = async (modelId: string) => {
    try {
      await invoke("set_active_model", { modelId });
      setActiveModelId(modelId);
    } catch (err) {
      console.error("Failed to select model:", err);
      setModelError(String(err));
    }
  };

  // Save a millisecond box once it is finished with. Rust clamps the number
  // and hands back what it stored, so the box always shows what is really set;
  // anything that is not a number falls back to the default.
  const saveMilliseconds = async (
    command: string,
    typed: string,
    fallback: number,
    show: (value: string) => void
  ) => {
    const wanted = Number.parseInt(typed, 10);
    try {
      const stored = await invoke<number>(command, {
        milliseconds: Number.isFinite(wanted) ? wanted : fallback,
      });
      show(String(stored));
    } catch (err) {
      console.error(`${command} failed:`, err);
      show(String(fallback));
    }
  };

  const formatSize = (bytes: number) => {
    if (bytes >= 1_000_000_000) {
      return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
    }
    return `${Math.round(bytes / 1_000_000)} MB`;
  };

  return (
    <main className="flex flex-col h-[calc(100vh-16px)] w-[calc(100vw-16px)] m-2 bg-[#171717] rounded-2xl shadow-2xl overflow-hidden">
      {/* Drag handle area */}
      <div
        className="absolute top-0 left-0 right-0 h-5 cursor-move z-50"
        onMouseDown={handleDrag}
      />

      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3">
        <div className="flex items-center gap-2">
          <Settings className="h-5 w-5 text-white/60" />
          <h1 className="text-lg font-semibold text-white">Settings</h1>
        </div>
        <Button
          variant="ghost"
          size="icon"
          className="h-8 w-8 text-white/60 hover:text-white hover:bg-white/10"
          onClick={handleClose}
        >
          <X className="h-4 w-4" />
        </Button>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-4">
        <div className="space-y-5 max-w-md mx-auto">
          {/* Dictation key. Above everything else: it works whichever backend
              is chosen, and it is the only way to use the app hands-free. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Dictation key
            </Label>
            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div>
                <span className="text-sm text-white font-mono">
                  {capturing ? "Press any key..." : shortcut}
                </span>
                <p className="text-xs text-white/40">
                  {capturing
                    ? "Escape to keep the current one"
                    : platform.shortcut_set_by_system
                      ? "Held by the desktop. Change it in its shortcut settings."
                      : "Starts and stops dictation from any app"}
                </p>
              </div>
              {platform.shortcut_set_by_system ? (
                <button
                  onClick={openShortcutSettings}
                  className="px-3 py-1.5 text-xs rounded-md transition-colors bg-white/10 text-white/80 hover:bg-white/20 hover:text-white"
                >
                  Change...
                </button>
              ) : (
                <button
                  onClick={() => {
                    setShortcutError(null);
                    setCapturing((on) => !on);
                  }}
                  className={`px-3 py-1.5 text-xs rounded-md transition-colors ${
                    capturing
                      ? "bg-white/20 text-white"
                      : "bg-white/10 text-white/80 hover:bg-white/20 hover:text-white"
                  }`}
                >
                  {capturing ? "Cancel" : "Change"}
                </button>
              )}
            </div>
            {shortcutError && (
              <p className="text-xs text-red-400">{shortcutError}</p>
            )}
          </div>

          {/* Startup. Next to the dictation key because both are about being
              able to dictate without going looking for the app first. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Startup
            </Label>
            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Start when the computer starts</span>
                <p className="text-xs text-white/40">
                  Omegawhisper appears in the {where} after logging in, ready
                  for the dictation key. No window opens.
                </p>
              </div>
              <button
                onClick={toggleStartAtLogin}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  startAtLogin ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    startAtLogin ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>
            {startAtLoginError && (
              <p className="text-xs text-red-400">{startAtLoginError}</p>
            )}
          </div>

          {/* Language. Chosen, Whisper is told and gets a style prompt in
              that language; left to detection, it gets no prompt at all,
              since a prompt in one language pulls the text into it. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Language
            </Label>
            <Select
              value={language}
              onValueChange={(v) => {
                setLanguage(v);
                invoke("set_language", { code: v }).catch(() => {});
              }}
            >
              <SelectTrigger className="bg-white/5 border-0 text-white">
                <SelectValue>
                  {LANGUAGES.find(([code]) => code === language)?.[1] ?? language}
                </SelectValue>
              </SelectTrigger>
              <SelectContent className="bg-neutral-800/95 backdrop-blur-xl border-0">
                {LANGUAGES.map(([code, name]) => (
                  <SelectItem
                    key={code}
                    value={code}
                    className="text-white/80 focus:bg-white/10 focus:text-white"
                  >
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p className="text-xs text-white/30">
              "As spoken" lets the model decide from the first words. Choosing a
              language also gets you better punctuation in it.
            </p>
          </div>

          {/* Indicator. What the little window draws while you speak. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Indicator
            </Label>
            <Select
              value={viz}
              onValueChange={(v) => {
                setViz(v);
                invoke("set_visualisation", { name: v }).catch(() => {});
              }}
            >
              <SelectTrigger className="bg-white/5 border-0 text-white">
                <SelectValue>
                  {VISUALISATIONS.find((v) => v.id === viz)?.name ?? viz}
                </SelectValue>
              </SelectTrigger>
              <SelectContent className="bg-neutral-800/95 backdrop-blur-xl border-0">
                {VISUALISATIONS.map((v) => (
                  <SelectItem
                    key={v.id}
                    value={v.id}
                    className="text-white/80 focus:bg-white/10 focus:text-white"
                  >
                    <span>{v.name}</span>
                    <span className="ml-2 text-xs text-white/40">{v.description}</span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          {/* Microphone */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Microphone
            </Label>
            <Select
              value={microphone ?? "system"}
              onValueChange={(v) => setMicrophone(v === "system" ? null : v)}
            >
              <SelectTrigger className="bg-white/5 border-0 text-white">
                <SelectValue>
                  {microphone
                    ? audioDevices.find((d) => d.name === microphone)?.label ?? microphone
                    : "Whatever the system is using"}
                </SelectValue>
              </SelectTrigger>
              <SelectContent className="bg-neutral-800/95 backdrop-blur-xl border-0">
                <SelectItem value="system" className="text-white/80 focus:bg-white/10 focus:text-white">
                  Whatever the system is using
                </SelectItem>
                {audioDevices.map((device) => (
                  <SelectItem
                    key={device.name}
                    value={device.name}
                    className="text-white/80 focus:bg-white/10 focus:text-white"
                  >
                    {device.label}
                    {device.is_default && " (system default)"}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {/* A microphone that has been unplugged since it was chosen is
                still shown here, because that is what will be looked for. */}
            {microphone && !audioDevices.some((d) => d.name === microphone) && (
              <p className="text-xs text-amber-400">
                {microphone} is not connected. The system's own microphone will
                be used until it is plugged back in.
              </p>
            )}
            {deviceError && <p className="text-xs text-red-400">{deviceError}</p>}

            {/* Boost. A multiplier on the microphone before the speech
                check, for one too quiet to pass it or too hot not to clip. */}
            <div className="p-3 bg-white/5 rounded-lg space-y-2">
              <div className="flex items-center justify-between">
                <div className="pr-3">
                  <span className="text-sm text-white">Boost</span>
                  <p className="text-xs text-white/40">
                    Makes the microphone louder or quieter before the app listens
                    for speech. Turn it up if it says it heard no speech while you
                    were talking.
                  </p>
                </div>
                <span className="text-sm text-white font-mono shrink-0">
                  {micBoost >= 10 ? micBoost.toFixed(0) : micBoost.toFixed(1)}x
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={SLIDER_STEPS}
                step={1}
                value={boostToSlider(micBoost)}
                onChange={(e) => setMicBoost(sliderToBoost(Number(e.target.value)))}
                onPointerUp={() => {
                  invoke<number>("set_mic_boost", { boost: micBoost })
                    .then(setMicBoost)
                    .catch(() => {});
                }}
                onKeyUp={() => {
                  invoke<number>("set_mic_boost", { boost: micBoost })
                    .then(setMicBoost)
                    .catch(() => {});
                }}
                className="w-full accent-green-500"
              />
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label className="text-xs uppercase tracking-wide text-white/50">
                Models
              </Label>
              <button
                onClick={() => setShowAllModels(!showAllModels)}
                className="text-xs text-white/50 hover:text-white/80 flex items-center gap-1"
              >
                {showAllModels ? "Show less" : "Show all"}
                {showAllModels ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
              </button>
            </div>

            {/* Model list */}
            <div className="space-y-2">
              {availableModels
                .filter(model => showAllModels || model.status === "downloaded" || ["moonshine-base", "parakeet-ultra-int8", "whisper-small"].includes(model.id))
                .map(model => {
                  const isDownloading = downloadingModels.has(model.id);
                  const progress = downloadProgress[model.id];
                  const isActive = activeModelId === model.id;
                  const isDownloaded = model.status === "downloaded";

                  return (
                    <div
                      key={model.id}
                      className={`p-3 rounded-lg transition-colors ${
                        isActive
                          ? "bg-white/15 ring-1 ring-white/20"
                          : "bg-white/5 hover:bg-white/10"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="text-sm font-medium text-white truncate">
                              {model.name}
                            </span>
                            <span className="text-xs text-white/40 shrink-0">
                              {formatSize(model.total_size_bytes)}
                            </span>
                            {isActive && (
                              <span className="text-xs bg-green-500/20 text-green-400 px-1.5 py-0.5 rounded shrink-0">
                                Active
                              </span>
                            )}
                          </div>
                          <p className="text-xs text-white/40 mt-0.5 truncate">
                            {model.description}
                          </p>
                          {/* Speed/Accuracy indicators */}
                          <div className="flex items-center gap-3 mt-1.5">
                            <div className="flex items-center gap-1">
                              <Zap className="h-3 w-3 text-yellow-400/70" />
                              <div className="w-12 h-1 bg-white/10 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-yellow-400/70"
                                  style={{ width: `${model.speed_score * 100}%` }}
                                />
                              </div>
                            </div>
                            <div className="flex items-center gap-1">
                              <Target className="h-3 w-3 text-blue-400/70" />
                              <div className="w-12 h-1 bg-white/10 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-blue-400/70"
                                  style={{ width: `${model.accuracy_score * 100}%` }}
                                />
                              </div>
                            </div>
                          </div>
                        </div>

                        {/* Action buttons */}
                        <div className="flex items-center gap-1 shrink-0">
                          {isDownloading ? (
                            <div className="flex items-center gap-2">
                              <Loader2 className="h-4 w-4 text-white/60 animate-spin" />
                              <span className="text-xs text-white/60">
                                {progress ? `${Math.round(progress.progress)}%` : "..."}
                              </span>
                            </div>
                          ) : isDownloaded ? (
                            <>
                              {!isActive && (
                                <Button
                                  variant="ghost"
                                  size="sm"
                                  onClick={() => handleSelectModel(model.id)}
                                  className="h-7 px-2 text-xs text-white/60 hover:text-white hover:bg-white/10"
                                >
                                  Use
                                </Button>
                              )}
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => handleDeleteModel(model.id)}
                                className="h-7 w-7 p-0 text-white/40 hover:text-red-400 hover:bg-red-400/10"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </Button>
                            </>
                          ) : (
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => handleDownloadModel(model.id)}
                              className="h-7 px-2 text-xs text-white/60 hover:text-white hover:bg-white/10"
                            >
                              <Download className="h-3.5 w-3.5 mr-1" />
                              Download
                            </Button>
                          )}
                        </div>
                      </div>

                      {/* Download progress bar */}
                      {isDownloading && progress && (
                        <div className="mt-2">
                          <div className="h-1 bg-white/10 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-white/60 transition-all duration-300"
                              style={{
                                width: `${((progress.current_file - 1) / progress.total_files * 100) + (progress.progress / progress.total_files)}%`
                              }}
                            />
                          </div>
                          <p className="text-xs text-white/30 mt-1">
                            {progress.file} ({progress.current_file}/{progress.total_files})
                          </p>
                        </div>
                      )}
                    </div>
                  );
                })}
            </div>

            {/* Error message */}
            {modelError && (
              <p className="text-xs text-red-400">
                Error: {modelError}
              </p>
            )}

            {/* Info */}
            <p className="text-xs text-white/30">
              Works offline. Whisper models support all languages; Parakeet is English only.
            </p>
          </div>

          {/* Where each model runs. Two switches because the two families
              answer differently, and one switch would have to be wrong for
              one of them. Both take effect on the next dictation.

              The model names under each switch come from the model list
              itself, so a model added later appears under the right switch
              without anyone remembering to update this. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Graphics card
            </Label>

            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Run Whisper on the graphics card</span>
                <p className="text-xs text-white/40">Through {platform.whisper_gpu}.</p>
                <ModelsAffected models={whisperModels} />
              </div>
              <button
                onClick={() => {
                  const next = !whisperGpu;
                  setWhisperGpu(next);
                  invoke("set_whisper_gpu", { enabled: next }).catch(() => {});
                }}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  whisperGpu ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    whisperGpu ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>

            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Run Parakeet and Moonshine on the graphics card</span>
                <p className="text-xs text-white/40">
                  {platform.onnx_gpu
                    ? `Through ${platform.onnx_gpu}.`
                    : "This build has no GPU runtime for these models, so they run on the processor either way."}
                </p>
                <ModelsAffected models={onnxModels} />
              </div>
              <button
                onClick={() => {
                  const next = !onnxGpu;
                  setOnnxGpu(next);
                  invoke("set_onnx_gpu", { enabled: next }).catch(() => {});
                }}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  onnxGpu ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    onnxGpu ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>

          </div>

          {/* Pause-shortening. Experimental, so it stays off unless it is
              asked for, and every number behind it can be changed here. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Pause-shortening
            </Label>

            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Shorten long pauses</span>
                <p className="text-xs text-white/40">
                  Cuts a long pause in the middle down to about 0.3 seconds
                  before the model reads the recording. The gap always stays, so
                  the full stop it puts there stays too.
                </p>
              </div>
              <button
                onClick={() => {
                  const next = !pauseShortening;
                  setPauseShortening(next);
                  invoke("set_pause_shortening", { enabled: next }).catch(() => {});
                }}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  pauseShortening ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    pauseShortening ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>

            {/* The rest only matter once it is on, so they are dimmed and
                switched off until then. */}
            <div className={pauseShortening ? "space-y-2" : "space-y-2 opacity-40"}>
              <div className="flex items-center justify-between gap-3 p-3 bg-white/5 rounded-lg">
                <div>
                  <span className="text-sm text-white">Cutoff time</span>
                  <p className="text-xs text-white/40">
                    A pause has to last this long before any of it is removed.
                    Below about 2000 it starts cutting the breaths between
                    sentences, which is where the full stops come from.
                  </p>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <Input
                    type="number"
                    min={500}
                    max={30000}
                    step={100}
                    disabled={!pauseShortening}
                    value={pauseCutoffMs}
                    onChange={(e) => setPauseCutoffMs(e.target.value)}
                    onBlur={() => saveMilliseconds(
                      "set_pause_cutoff_ms", pauseCutoffMs, 2200, setPauseCutoffMs
                    )}
                    className="w-20 h-8 bg-white/10 border-0 text-white text-sm text-right"
                  />
                  <span className="text-xs text-white/40">ms</span>
                </div>
              </div>

              <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
                <div className="pr-3">
                  <span className="text-sm text-white">Protect the start</span>
                  <p className="text-xs text-white/40">
                    Never cut near the first words. The model reads the language
                    and the writing style from them, and the rest of the text
                    follows that.
                  </p>
                </div>
                <button
                  disabled={!pauseShortening}
                  onClick={() => {
                    const next = !pauseProtectOpening;
                    setPauseProtectOpening(next);
                    invoke("set_pause_protect_opening", { enabled: next }).catch(() => {});
                  }}
                  className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                    pauseProtectOpening ? "bg-green-500" : "bg-white/20"
                  }`}
                >
                  <div
                    className={`w-4 h-4 rounded-full bg-white transition-transform ${
                      pauseProtectOpening ? "translate-x-5" : "translate-x-0.5"
                    }`}
                  />
                </button>
              </div>

              <div className="flex items-center justify-between gap-3 p-3 bg-white/5 rounded-lg">
                <div>
                  <span className="text-sm text-white">How much of the start</span>
                  <p className="text-xs text-white/40">
                    Counted from the first word spoken, not from the moment
                    recording began, so a slow start does not use it up.
                  </p>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <Input
                    type="number"
                    min={0}
                    max={30000}
                    step={500}
                    disabled={!pauseShortening || !pauseProtectOpening}
                    value={pauseOpeningMs}
                    onChange={(e) => setPauseOpeningMs(e.target.value)}
                    onBlur={() => saveMilliseconds(
                      "set_pause_opening_ms", pauseOpeningMs, 1500, setPauseOpeningMs
                    )}
                    className="w-20 h-8 bg-white/10 border-0 text-white text-sm text-right"
                  />
                  <span className="text-xs text-white/40">ms</span>
                </div>
              </div>
            </div>
          </div>

          {/* Typing while you talk, and ending on silence. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              While you talk
            </Label>

            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Type each sentence as you finish it</span>
                <p className="text-xs text-white/40">
                  A pause ends the sentence, and it is typed while you say the
                  next one. Typed text cannot be taken back, and the model
                  reads each sentence on its own, so punctuation and the
                  language it picks can differ from a whole recording.
                </p>
              </div>
              <button
                onClick={() => {
                  const next = !liveTyping;
                  setLiveTyping(next);
                  invoke("set_live_typing", { enabled: next }).catch(() => {});
                }}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  liveTyping ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    liveTyping ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>

            <div className={liveTyping ? "space-y-2" : "space-y-2 opacity-40"}>
              <div className="flex items-center justify-between gap-3 p-3 bg-white/5 rounded-lg">
                <div>
                  <span className="text-sm text-white">Pause that ends a sentence</span>
                  <p className="text-xs text-white/40">
                    Shorter types sooner but cuts a sentence you only paused in.
                  </p>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <Input
                    type="number"
                    min={300}
                    max={10000}
                    step={100}
                    disabled={!liveTyping}
                    value={livePauseMs}
                    onChange={(e) => setLivePauseMs(e.target.value)}
                    onBlur={() => saveMilliseconds(
                      "set_live_pause_ms", livePauseMs, 700, setLivePauseMs
                    )}
                    className="w-20 h-8 bg-white/10 border-0 text-white text-sm text-right"
                  />
                  <span className="text-xs text-white/40">ms</span>
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Automatically stop after silence</span>
                <p className="text-xs text-white/40">
                  Ends the recording by itself when you stop talking. It waits
                  twice your longest pause so far, never under 2 seconds and
                  never over the limit below.
                </p>
              </div>
              <button
                onClick={() => {
                  const next = !silenceStop;
                  setSilenceStop(next);
                  invoke("set_silence_stop", { enabled: next }).catch(() => {});
                }}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  silenceStop ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    silenceStop ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>

            <div className={silenceStop ? "space-y-2" : "space-y-2 opacity-40"}>
              <div className="flex items-center justify-between gap-3 p-3 bg-white/5 rounded-lg">
                <div>
                  <span className="text-sm text-white">Silence before auto-stopping dictation</span>
                  <p className="text-xs text-white/40">
                    The most it will wait. Also how long a recording nobody
                    talks into lasts.
                  </p>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <Input
                    type="number"
                    min={1000}
                    max={60000}
                    step={500}
                    disabled={!silenceStop}
                    value={silenceStopMs}
                    onChange={(e) => setSilenceStopMs(e.target.value)}
                    onBlur={() => saveMilliseconds(
                      "set_silence_stop_ms", silenceStopMs, 3500, setSilenceStopMs
                    )}
                    className="w-20 h-8 bg-white/10 border-0 text-white text-sm text-right"
                  />
                  <span className="text-xs text-white/40">ms</span>
                </div>
              </div>
            </div>

            <div className={silenceStop ? "" : "opacity-40"}>
              <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
                <div className="pr-3">
                  <span className="text-sm text-white">Resume when you keep talking</span>
                  <p className="text-xs text-white/40">
                    After an automatic stop the microphone stays on a moment.
                    Speak again and the dictation carries on without the key.
                  </p>
                </div>
                <button
                  disabled={!silenceStop}
                  onClick={() => {
                    const next = !autoResume;
                    setAutoResume(next);
                    invoke("set_auto_resume", { enabled: next }).catch(() => {});
                  }}
                  className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                    autoResume ? "bg-green-500" : "bg-white/20"
                  }`}
                >
                  <div
                    className={`w-4 h-4 rounded-full bg-white transition-transform ${
                      autoResume ? "translate-x-5" : "translate-x-0.5"
                    }`}
                  />
                </button>
              </div>
            </div>

            <div className={silenceStop && autoResume ? "space-y-2" : "space-y-2 opacity-40"}>
              <div className="flex items-center justify-between gap-3 p-3 bg-white/5 rounded-lg">
                <div>
                  <span className="text-sm text-white">How long it keeps listening</span>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <Input
                    type="number"
                    min={1000}
                    max={30000}
                    step={500}
                    disabled={!silenceStop || !autoResume}
                    value={autoResumeMs}
                    onChange={(e) => setAutoResumeMs(e.target.value)}
                    onBlur={() => saveMilliseconds(
                      "set_auto_resume_ms", autoResumeMs, 6000, setAutoResumeMs
                    )}
                    className="w-20 h-8 bg-white/10 border-0 text-white text-sm text-right"
                  />
                  <span className="text-xs text-white/40">ms</span>
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Remove trailing dots and fillers</span>
                <p className="text-xs text-white/40">
                  A sentence cut while you hesitate comes back as "and then,
                  uh, uh...". This drops the dots and the "uh" before typing.
                </p>
              </div>
              <button
                onClick={() => {
                  const next = !tidyEnds;
                  setTidyEnds(next);
                  invoke("set_tidy_sentence_ends", { enabled: next }).catch(() => {});
                }}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  tidyEnds ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    tidyEnds ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>

            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div className="pr-3">
                <span className="text-sm text-white">Press Enter when done</span>
                <p className="text-xs text-white/40">
                  Once the dictation is over and typed, Enter is pressed in the
                  app you spoke into, which sends a chat message. Leave it off
                  for documents.
                </p>
              </div>
              <button
                onClick={() => {
                  const next = !autoEnter;
                  setAutoEnter(next);
                  invoke("set_auto_enter", { enabled: next }).catch(() => {});
                }}
                className={`shrink-0 w-10 h-5 rounded-full transition-colors ${
                  autoEnter ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    autoEnter ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>
          </div>

          {/* Diagnostics. Its own section: it has nothing to do with which
              backend is chosen, and it lived under the local-only settings
              where it vanished if you switched backend. */}
          <div className="space-y-2">
            <Label className="text-xs uppercase tracking-wide text-white/50">
              Diagnostics
            </Label>
            <div className="flex items-center justify-between p-3 bg-white/5 rounded-lg">
              <div>
                <span className="text-sm text-white">Show debug stats</span>
                <p className="text-xs text-white/40">Live microphone numbers, and one line per dictation</p>
              </div>
              <button
                onClick={() => {
                  const next = !showDebugStats;
                  setShowDebugStats(next);
                  invoke("set_debug_stats", { enabled: next }).catch(() => {});
                }}
                className={`w-10 h-5 rounded-full transition-colors ${
                  showDebugStats ? "bg-green-500" : "bg-white/20"
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform ${
                    showDebugStats ? "translate-x-5" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>
          </div>

          {/* Version */}
          {appVersion && (
            <div className="pt-4 mt-4 border-t border-white/10">
              <p className="text-xs text-white/30 text-center">
                Omegawhisper v{appVersion}
              </p>
            </div>
          )}
        </div>
      </div>
    </main>
  );
}
