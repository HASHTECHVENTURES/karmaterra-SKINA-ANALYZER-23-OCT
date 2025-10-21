import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import { GoogleGenAI, Modality } from "@google/genai";

// =================================================================================
// 1. TYPE DEFINITIONS - FOR AI-DRIVEN IMAGE GENERATION
// =================================================================================

type AnalysisCategory =
  | 'pigmentation'
  | 'unevenSkinTone'
  | 'antiAgeing'
  | 'freckles'
  | 'tanRemoval'
  | 'darkSpots'
  | 'dryness'
  | 'sebumControl'
  | 'acne'
  | 'fineLines'
  | 'crowsFeet'
  | 'underEye'
  | 'brightening'
  // New Categories
  | 'pimples'
  | 'wrinkles'
  | 'redness'
  | 'soreness';


// --- Report and Image Types ---
interface AnalysisItem {
  severity: string;
  recommendations: string[];
}

interface AnalysisReport {
  skinTone: AnalysisItem;
  skinType: AnalysisItem;
  brightening: AnalysisItem;
  tanLevel: AnalysisItem;
  sebumControl: AnalysisItem;
  underEye: AnalysisItem;
  pigmentation: AnalysisItem;
  unevenSkinTone: AnalysisItem;
  wrinkles: AnalysisItem;
  acne: AnalysisItem;
  freckles: AnalysisItem;
  dryness: AnalysisItem;
  // New report items
  pimples: AnalysisItem;
  redness: AnalysisItem;
  soreness: AnalysisItem;
}

type MarkedImages = Partial<Record<AnalysisCategory, string>>;


// =================================================================================
// 2. AI PROMPTS - HYPER-SPECIFIC & STRICT FOR VISUAL GENERATION
// =================================================================================

const PROMPTS: Partial<Record<AnalysisCategory, string>> = {
  underEye: `You are a dermatological image-annotation AI. YOUR ONE AND ONLY JOB is to detect and trace true under-eye dark circles. **CRITICAL TASK:** Draw a THIN, DASHED, YELLOW curve (crescent shape) EXACTLY along the natural under-eye contour where shadows indicate dark circles. **ABSOLUTE PROHIBITIONS:** DO NOT draw on other parts of the face. DO NOT add text. Return ONLY the edited image.`,
  pigmentation: `You are a forensic imaging analyst. Your task is to identify real, irregular patches of hyperpigmentation on the skin. **CRITICAL TASK:** Apply a subtle, semi-transparent BROWN overlay ONLY on these specific patches. The original skin texture MUST be clearly visible underneath. **FAILURE CONDITIONS:** DO NOT trace the nose, eyebrows, lips, or general face outline. DO NOT use opaque colors. DO NOT add any text. Return ONLY the edited image.`,
  darkSpots: `You are a clinical imaging AI. Your ONLY task is to identify and circle distinct, individual dark spots. Use a SMALL, TIGHT, THIN, SOLID, BROWN circle around each individual spot. Do not mark general pigmentation patches, freckles, or shadows. Return ONLY the edited image.`,
  acne: `You are a clinical imaging AI. Your task is to identify inflamed acne lesions (pimples, pustules). Encircle EACH lesion with a SMALL, TIGHT, THIN, DASHED, RED circle. Do not mark moles, freckles, or pores. Focus only on inflamed, red blemishes. Return ONLY the edited image.`,
  pimples: `You are a micro-dermatology AI. Your specific task is to identify pustules within acne lesions. Place a single, small, solid BRIGHT RED dot precisely in the center of the white/yellow head of each pustule. DO NOT circle the lesion. Your focus is only on marking the pustule's center. Return ONLY the edited image.`,
  fineLines: `You are a specialist AI for detecting fine lines. Your task is to trace ONLY subtle, shallow fine lines on the face. Use a THIN, dashed, CYAN line. Do not trace deep wrinkles or facial contours. Return ONLY the edited image.`,
  wrinkles: `You are a dermatological imaging specialist. Your task is to trace ONLY deep, established wrinkles, like nasolabial folds or prominent forehead lines. Use a THICK, solid, ORANGE line. Do not trace fine lines. The line must be noticeably thicker than markings for fine lines. Return ONLY the edited image.`,
  redness: `You are a skin visualization AI. Your task is to identify areas of general skin redness or irritation (not individual pimples). Apply a very subtle, semi-transparent, RED heatmap overlay ONLY on these specific areas. The original skin texture MUST be clearly visible underneath. DO NOT use opaque colors. Return ONLY the edited image.`,
  soreness: `You are a skin sensitivity analysis AI. Your task is to identify areas that appear sore, chapped, or highly irritated. Highlight these specific patches with a subtle, semi-transparent, PINK overlay. The original skin texture MUST be visible. This is for soreness, not just redness. Return ONLY the edited image.`,
};


// =================================================================================
// 3. API SERVICE LOGIC
// =================================================================================

const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

async function getAiTextReport(base64ImageData: string): Promise<AnalysisReport> {
  const response = await ai.models.generateContent({
    model: 'gemini-2.5-pro',
    contents: {
        parts: [
            { inlineData: { data: base64ImageData, mimeType: 'image/jpeg' } },
            { text: 'Analyze this image and provide a detailed skin analysis report in JSON format. Include severity and recommendations for: skinTone, skinType, brightening, tanLevel, sebumControl, underEye, pigmentation (consolidating dark spots), wrinkles (consolidating fine lines), acne, pimples, redness, soreness, freckles, and dryness.' }
        ]
    },
    config: {
        responseMimeType: 'application/json',
        responseSchema: {
            type: 'OBJECT',
            properties: {
                skinTone: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                skinType: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                brightening: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                tanLevel: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                sebumControl: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                underEye: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                pigmentation: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                unevenSkinTone: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                wrinkles: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                acne: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                freckles: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                dryness: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                pimples: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                redness: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
                soreness: { type: 'OBJECT', properties: { severity: { type: 'STRING' }, recommendations: { type: 'ARRAY', items: { type: 'STRING' } } } },
            },
        },
    },
  });
  return JSON.parse(response.text.trim());
}

async function getAiMarkedImage(base64ImageData: string, prompt: string): Promise<string> {
    const response = await ai.models.generateContent({
        model: 'gemini-2.5-flash-image',
        contents: {
            parts: [
                { inlineData: { data: base64ImageData, mimeType: 'image/jpeg' } },
                { text: prompt }
            ]
        },
        config: { responseModalities: [Modality.IMAGE] },
    });

    for (const part of response.candidates[0].content.parts) {
        if (part.inlineData) {
            return `data:image/png;base64,${part.inlineData.data}`;
        }
    }
    throw new Error('No image data found in response');
}

// =================================================================================
// 4. UI COMPONENTS
// =================================================================================

const CATEGORY_DETAILS: Partial<Record<AnalysisCategory, { title: string; icon: React.ReactElement }>> = {
    underEye: { title: 'Dark Circles Detection', icon: <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" width="24" height="24"><path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/></svg> },
    pigmentation: { title: 'Hyperpigmentation Patches', icon: <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" width="24" height="24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8zM12 6c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm0 12c-2.21 0-4-1.79-4-4h2c0 1.1.9 2 2 2s2-.9 2-2h2c0 2.21-1.79 4-4 4z"/></svg> },
    darkSpots: { title: 'Individual Dark Spots', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2c-5.52 0-10 4.48-10 10s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-5 13c.55 0 1 .45 1 1s-.45 1-1 1-1-.45-1-1 .45-1 1-1zm10 0c.55 0 1 .45 1 1s-.45 1-1 1-1-.45-1-1 .45-1 1-1zm-5-6c1.1 0 2 .9 2 2s-.9 2-2 2-2-.9-2-2 .9-2 2-2z"/></svg> },
    acne: { title: 'Inflamed Acne Lesions', icon: <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" width="24" height="24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 4c1.1 0 2 .9 2 2s-.9 2-2 2-2-.9-2-2 .9-2 2-2zm0 13c-2.67 0-8 1.34-8 4v3h16v-3c0-2.66-5.33-4-8-4z"/></svg> },
    pimples: { title: 'Pimples (Red Dots)', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 15c-1.66 0-3-1.34-3-3s1.34-3 3-3 3 1.34 3 3-1.34 3-3 3zm0-8c-.55 0-1-.45-1-1s.45-1 1-1 1 .45 1 1-.45 1-1 1z"/></svg> },
    wrinkles: { title: 'Wrinkles (Orange Lines)', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12 20.25c-4.55 0-8.25-3.7-8.25-8.25S7.45 3.75 12 3.75s8.25 3.7 8.25 8.25-3.7 8.25-8.25 8.25zM12 5.25c-3.72 0-6.75 3.03-6.75 6.75s3.03 6.75 6.75 6.75 6.75-3.03 6.75-6.75S15.72 5.25 12 5.25zm-1.5 8.55v-4.5h1.5v3h3v1.5h-4.5z"/></svg> },
    fineLines: { title: 'Fine Lines (Cyan Lines)', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M3 17h18v-2H3v2zm0-5h18v-2H3v2zm0-5h18V5H3v2z"/></svg> },
    redness: { title: 'Redness Patches', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12,2C6.48,2,2,6.48,2,12s4.48,10,10,10,10-4.48,10-10S17.52,2,12,2z M16.24,14.83c-0.83,0.83-1.94,1.32-3.1,1.32 c-0.29,0-0.57-0.03-0.85-0.08c-1.3-0.27-2.43-1.03-3.18-2.1c-0.75-1.07-1.08-2.38-0.92-3.69c0.16-1.3,0.82-2.48,1.79-3.31 C10.86,6.1,11.96,5.62,13.12,5.62c0.29,0,0.57,0.03,0.85,0.08c1.3,0.27,2.43,1.03,3.18,2.1 C17.9,8.87,18.23,10.18,18.07,11.49c-0.16,1.3-0.82,2.48-1.79,3.31L16.24,14.83z"/></svg> },
    soreness: { title: 'Soreness Patches', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z"/></svg> },
    tanRemoval: { title: 'Tan Level', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2c5.52 0 10 4.48 10 10s-4.48 10-10 10S2 17.52 2 12 6.48 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8zM12 6c-3.31 0-6 2.69-6 6s2.69 6 6 6 6-2.69 6-6-2.69-6-6-6zm0 10c-2.21 0-4-1.79-4-4s1.79-4 4-4 4 1.79 4 4-1.79 4-4 4z"/></svg> },
    brightening: { title: 'Brightening', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12 4c-4.41 0-8 3.59-8 8s3.59 8 8 8 8-3.59 8-8-3.59-8-8-8zm0 14c-3.31 0-6-2.69-6-6s2.69-6 6-6 6 2.69 6 6-2.69 6-6 6zM13 7h-2v4H7v2h4v4h2v-4h4v-2h-4V7z"/></svg> },
    sebumControl: { title: 'Sebum Control', icon: <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2c5.52 0 10 4.48 10 10s-4.48 10-10 10S2 17.52 2 12 6.48 2 12 2zm-1 14.17c0-2.84 2.69-5.43 6-5.87V10c-3.31 0-6 2.69-6 6h1z"/></svg> },
};

const DISPLAY_ORDER: AnalysisCategory[] = ['underEye', 'pigmentation', 'darkSpots', 'acne', 'pimples', 'fineLines', 'wrinkles', 'redness', 'soreness'];

const AnalysisSection: React.FC<{ title: string; type: AnalysisCategory; data: AnalysisItem; icon: React.ReactElement; isActive: boolean; onClick: (type: AnalysisCategory) => void; }> = ({ title, type, data, icon, isActive, onClick }) => (
    <div className={`report-section ${isActive ? 'active' : ''}`} onClick={() => onClick(type)} role="button" tabIndex={0} aria-pressed={isActive} onKeyDown={(e) => e.key === 'Enter' && onClick(type)}>
        <div className="section-header">{icon}<h3>{title}</h3></div>
        <p className="severity">Severity: <span className={`severity-level severity-${data?.severity?.toLowerCase().replace(' ', '-')}`}>{data?.severity || 'N/A'}</span></p>
        <h4>Recommendations:</h4>
        <ul className="recommendations-list">{data?.recommendations?.map((rec, index) => <li key={index}>{rec}</li>)}</ul>
    </div>
);

const InfoSection: React.FC<{title: string; value: string; icon: React.ReactElement}> = ({title, value, icon}) => (
     <div className="report-section non-clickable">
        <div className="section-header">
            {icon}
            <h3>{title}: <span className="info-value">{value}</span></h3>
        </div>
    </div>
);

const ReportCard: React.FC<{ report: AnalysisReport; activeMarking: AnalysisCategory | 'none'; onSectionClick: (type: AnalysisCategory) => void; }> = ({ report, activeMarking, onSectionClick }) => {
    // A consolidated report mapping for easier access
    const consolidatedReport = {
        ...report,
        fineLines: report.wrinkles,
        wrinkles: report.wrinkles,
        darkSpots: report.pigmentation,
    };

    return (
        <div className="report-card">
            <h2>Your Skin Report</h2>
            <h3 className="report-subtitle">Skin Profile</h3>
            <InfoSection title="Skin Tone" value={report.skinTone.severity} icon={<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" width="24" height="24"><path d="M12 3c-4.97 0-9 4.03-9 9s4.03 9 9 9c.83 0 1.5-.67 1.5-1.5 0-.39-.15-.74-.39-1.01-.23-.26-.38-.61-.38-.99 0-.83.67-1.5 1.5-1.5H16c2.76 0 5-2.24 5-5 0-4.42-4.03-8-9-8zm-3 10c-.83 0-1.5-.67-1.5-1.5S8.17 10 9 10s1.5.67 1.5 1.5S9.83 13 9 13zm3-5c-.83 0-1.5-.67-1.5-1.5S11.17 5 12 5s1.5.67 1.5 1.5S12.83 8 12 8zm3 5c-.83 0-1.5-.67-1.5-1.5S14.17 10 15 10s1.5.67 1.5 1.5S15.83 13 15 13z"/></svg>} />
            <InfoSection title="Skin Type" value={report.skinType.severity} icon={<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" width="24" height="24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 18c-4.42 0-8-3.58-8-8s3.58-8 8-8 8 3.58 8 8-3.58 8-8 8zM7.5 12c0-2.48 2.02-4.5 4.5-4.5s4.5 2.02 4.5 4.5-2.02 4.5-4.5 4.5S7.5 14.48 7.5 12z"/></svg>} />
            
            <h3 className="report-subtitle">Overall Condition</h3>
            {CATEGORY_DETAILS.brightening && <InfoSection title="Brightening" value={report.brightening.severity} icon={CATEGORY_DETAILS.brightening.icon} />}
            {CATEGORY_DETAILS.tanRemoval && <InfoSection title="Tan Level" value={report.tanLevel.severity} icon={CATEGORY_DETAILS.tanRemoval.icon} />}
            {CATEGORY_DETAILS.sebumControl && <InfoSection title="Sebum Control" value={report.sebumControl.severity} icon={CATEGORY_DETAILS.sebumControl.icon} />}

             <h3 className="report-subtitle">Visual Analysis</h3>
            {DISPLAY_ORDER.map(key => {
                const dataKey = ['fineLines', 'wrinkles'].includes(key) ? 'wrinkles'
                              : ['darkSpots'].includes(key) ? 'pigmentation'
                              : key;
                
                const details = CATEGORY_DETAILS[key];
                const data = consolidatedReport[dataKey as keyof typeof consolidatedReport];
                if (!details || !data) return null;
                
                return <AnalysisSection key={key} title={details.title} type={key} data={data} icon={details.icon} isActive={activeMarking === key} onClick={onSectionClick} />
            })}
        </div>
    );
};

const ResultView: React.FC<{ textReport: AnalysisReport; markedImages: MarkedImages; capturedImage: string; onAnalyzeAgain: () => void; }> = ({ textReport, markedImages, capturedImage, onAnalyzeAgain }) => {
    const [activeMarking, setActiveMarking] = useState<AnalysisCategory | 'none'>('none');
    
    const displayedImage = activeMarking !== 'none' ? (markedImages[activeMarking] || capturedImage) : capturedImage;

    return (
        <div className="result-view">
            <div className="result-content">
                <div className="result-image-container">
                    <img key={displayedImage} src={displayedImage} alt="Your Analysis Photo" className="result-image-final" />
                </div>
                <ReportCard report={textReport} activeMarking={activeMarking} onSectionClick={(type) => setActiveMarking(prev => prev === type ? 'none' : type)} />
            </div>
            <div className="controls">
                <button onClick={onAnalyzeAgain} className="action-button">Analyze Again</button>
            </div>
        </div>
    );
};

const CaptureView: React.FC<{ isAnalyzing: boolean; onStartAnalysis: (imageDataUrl: string) => void; }> = ({ isAnalyzing, onStartAnalysis }) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  useEffect(() => {
    const startCamera = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: 1280, height: 720 }, });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          streamRef.current = stream;
        }
      } catch (err) {
        console.error("Error accessing camera:", err);
      }
    };
    startCamera();
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
      }
    };
  }, []);

  const handleCapture = () => {
    if (!videoRef.current) return;
    const canvas = document.createElement('canvas');
    canvas.width = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;
    const context = canvas.getContext("2d");
    if (context) {
      context.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    }
    const imageUrl = canvas.toDataURL('image/jpeg');
    onStartAnalysis(imageUrl);
  };
  
  return (
    <div className="capture-view">
      <div className="media-container">
        <video ref={videoRef} autoPlay playsInline muted className="video-feed" />
        {isAnalyzing && (
          <div className="overlay">
            <div className="spinner"></div>
            <p>Analyzing your skin... (This may take a moment)</p>
          </div>
        )}
        <div className="face-guide"></div>
      </div>
      <div className="controls">
        <button onClick={handleCapture} className="action-button" disabled={isAnalyzing}>
          Start Analysis
        </button>
      </div>
    </div>
  );
};

// =================================================================================
// 5. MAIN APP COMPONENT
// =================================================================================

const App = () => {
  const [appState, setAppState] = useState<'streaming' | 'analyzing' | 'result' | 'error'>('streaming');
  const [error, setError] = useState('');
  const [textReport, setTextReport] = useState<AnalysisReport | null>(null);
  const [markedImages, setMarkedImages] = useState<MarkedImages | null>(null);
  const [capturedImage, setCapturedImage] = useState<string | null>(null);

  const handleStartAnalysis = async (imageDataUrl: string) => {
    setAppState('analyzing');
    setCapturedImage(imageDataUrl);
    try {
        const base64Data = imageDataUrl.split(',')[1];
        
        // --- Perform all API calls in parallel for maximum speed ---
        const promises: Promise<any>[] = [
            getAiTextReport(base64Data)
        ];
        
        DISPLAY_ORDER.forEach(key => {
            const prompt = PROMPTS[key];
            if (prompt) {
                promises.push(getAiMarkedImage(base64Data, prompt));
            }
        });

        const results = await Promise.all(promises);

        const report = results[0] as AnalysisReport;
        const images: MarkedImages = {};
        DISPLAY_ORDER.forEach((key, index) => {
            images[key] = results[index + 1] as string;
        });

        setTextReport(report);
        setMarkedImages(images);
        setAppState('result');

    } catch (apiError: any) {
        console.error("API Error:", apiError);
        if (apiError?.message?.includes('quota')) {
            setError("Analysis limit reached. You've exceeded the usage quota for this demo. Please try again later.");
        } else {
            setError("Sorry, the analysis failed. This can happen with complex lighting. Please try again.");
        }
        setAppState('error');
    }
  };

  const handleAnalyzeAgain = () => {
    setError('');
    setTextReport(null);
    setMarkedImages(null);
    setCapturedImage(null);
    setAppState('streaming');
  };

  const renderContent = () => {
    switch (appState) {
        case 'result':
            return textReport && markedImages && capturedImage && (
                <ResultView 
                    textReport={textReport}
                    markedImages={markedImages}
                    capturedImage={capturedImage}
                    onAnalyzeAgain={handleAnalyzeAgain}
                />
            );
        case 'error':
            return (
                <div className="error-view">
                    <p className="error-message">{error}</p>
                    <button onClick={handleAnalyzeAgain} className="action-button">Try Again</button>
                </div>
            );
        case 'streaming':
        case 'analyzing':
            return (
                <CaptureView 
                    isAnalyzing={appState === 'analyzing'}
                    onStartAnalysis={handleStartAnalysis} 
                />
            );
        default:
            return null;
    }
  };

  return (
    <main className="container">
      <h1>Personalized Skin Advisor</h1>
      <p className="subtitle">Get an instant AI-powered analysis of your skin.</p>
      <div className="analyzer-wrapper">
        {renderContent()}
      </div>
    </main>
  );
};

// =================================================================================
// 6. RENDER ROOT
// =================================================================================

const root = createRoot(document.getElementById("root")!);
root.render(<App />);