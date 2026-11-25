
# kairos

> **Finansal veriler üzerinde nedensel algı sistemi.**

### 🧠 Mimari Entegrasyon: Chrononavi & Atlas-Mind

Yakın zamanda `chrononavi`, `atlas-mind` ve `kairos` arasında devasa bir mimari entegrasyonu tamamladık:
- **Sürekli Algılar:** `kairos`un sürekli algıları doğrudan `chrononavi`nin `DeepRanker` modeline entegre edildi.
- **PhaseNeuron Entegrasyonu:** `atlas-mind`ın PhaseNeuron'u ile birlikte çalışarak sıralama mekanizmasına dinamik yenilik kapısı ve homeostazi düzeltmeleri ekler.

```mermaid
flowchart TD
    P[kairos Sürekli Algıları] -->|CausalPerceptionBus| D[chrononavi DeepRanker]
    A[atlas-mind PhaseNeuron] --> D
    D --> N[Dinamik Yenilik Kapısı & Homeostazi]
    N --> O[Adaptif Sıralama Politikası]
```

Bu projenin tam detayları ve kullanım kılavuzu için lütfen İngilizce belgeye bakınız: [README.md](README.md).
