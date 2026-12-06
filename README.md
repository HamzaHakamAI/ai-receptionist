# 🎙️ Multilingual AI Receptionist & Voice Appointment Agent

A 24/7 AI-powered receptionist and appointment booking assistant built with **FastAPI**, **Gemini API**, **Supabase**, and **Web Speech API**. Capable of conversing naturally in **English, Urdu, and Punjabi** via both voice and text while saving verified bookings directly to a live PostgreSQL database.

🔗 **Live Demo:** [https://ai-receptionist-kappa-five.vercel.app]

## ✨ Key Features
- **Multilingual Voice & Text:** Automatically detects and responds in English, Urdu, or Punjabi with speech-to-text input and text-to-speech replies.
- **Real-Time Date & Time Awareness:** Dynamically resolves relative dates ("tomorrow", "next week") against live server time.
- **Structured Tool Calling:** Uses Gemini function calling to validate customer name, phone number, service, date, and time before confirming bookings.
- **Live Database Integration:** Stores confirmed appointments in Supabase (`public.appointments`) in real time.

## 🛠️ Tech Stack
- **Backend:** Python, FastAPI, Uvicorn
- **AI Engine:** Google Gemini API (`google-genai`)
- **Database:** Supabase (PostgreSQL)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, Web Speech API
- **Deployment:** Vercel

## 📞 Contact
Built by **Hamza Hakam** — Available for custom AI automation & web development projects.  
📱 WhatsApp: `+92 322 4234426`
