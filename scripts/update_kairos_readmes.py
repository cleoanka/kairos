import re
import os

def update_kairos():
    if os.path.exists("README.md"):
        with open("README.md", "r") as file:
            content = file.read()

        if "Architecture Integration: Chrononavi & Atlas-Mind" not in content:
            en_section = """
### 🧠 Architecture Integration: Chrononavi & Atlas-Mind

We recently completed a massive architectural integration between `chrononavi`, `atlas-mind`, and `kairos`:
- **Continuous Percepts:** `kairos`'s continuous percepts are now directly integrated into `chrononavi`'s `DeepRanker`.
- **PhaseNeuron Integration:** Working alongside `atlas-mind`'s PhaseNeuron, this adds dynamic novelty gating and homeostasis fixes to the ranking mechanism.

```mermaid
flowchart TD
    P[kairos Continuous Percepts] -->|CausalPerceptionBus| D[chrononavi DeepRanker]
    A[atlas-mind PhaseNeuron] --> D
    D --> N[Dynamic Novelty Gating & Homeostasis]
    N --> O[Adaptive Ranking Policy]
```
"""
            if "## Overview" in content:
                content = content.replace("## Overview", en_section + "\n## Overview")
            elif "## The Problem" in content:
                content = content.replace("## The Problem", en_section + "\n## The Problem")
            else:
                # find the first h2 and insert before it
                match = re.search(r'\n## ', content)
                if match:
                    idx = match.start()
                    content = content[:idx] + "\n" + en_section + "\n" + content[idx:]
                else:
                    content = content + "\n" + en_section
                
            with open("README.md", "w") as file:
                file.write(content)

    # Create README.tr.md
    tr_section = """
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
"""
    with open("README.tr.md", "w") as file:
        file.write(tr_section)

if __name__ == "__main__":
    update_kairos()
