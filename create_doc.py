import os

try:
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
except ImportError:
    print("python-docx is not installed. Please install it.")
    exit(1)

slides_content = [
    ("Slide 1: Title Slide", [
        "Project Title: An Integrated Multi-Modular Framework for Automated Wood Species Identification, Surface Defect Detection, and Heuristic Furniture Recommendation",
        "Domain: Applied Computer Vision and Machine Learning",
        "Project Team: Mrunali, Shweta, Shreya, Atharva",
        "Project Guide: [Guide’s Name]",
        "Evaluation Phase: Mid-Semester Evaluation (MSE)"
    ]),
    ("Slide 2: Problem Statement", [
        "Industry Reliance on Manual Operations: The global timber processing industry remains fundamentally reliant on subjective manual visual inspection for species classification and defect grading.",
        "Inherent Limitations: Manual evaluation introduces high inter-observer variability, is acutely prone to human error, suffers from significant throughput bottlenecks, and lacks a reproducible, quantitative standard.",
        "Proposed Resolution: The development of a fully automated, end-to-end intelligent diagnostic system designed to algorithmically classify botanical wood species, execute real-time spatial detection of structural surface anomalies, compute a mathematically transparent visual quality index, and subsequently output structurally viable furniture application recommendations."
    ]),
    ("Slide 3: Introduction & Architectural Overview", [
        "Contextual Background: Timber is a biological composite material exhibiting high natural variance. Rigorous grading controls are critical to mitigate structural failures and optimize resource utilization.",
        "System Architecture (Four-Stage Pipeline):",
        " - Module 1 (Mrunali): Feature Engineering (GLCM & LBP) coupled with a Support Vector Machine (SVM) for precise botanical species classification.",
        " - Module 2 (Shweta): Deployment of the YOLOv8 Nano deep learning architecture for real-time localization of 8 distinct surface defect variants.",
        " - Module 3 (Shreya): A customized algorithmic rule-engine that calculates the Bounding-Box Area Union to assign deterministic visual grades (A/B/C/Reject).",
        " - Module 4/5 (Atharva): Integration of a heuristic rule-engine and Streamlit-based web framework for dynamic furniture suitability recommendations."
    ]),
    ("Slide 4: Literature Survey", [
        "1. Zhang et al. (2024, IEEE Access): Modified YOLOv8 with attention modules. (94.2% mAP). Prox: Superior inference speed. Cons: Decreased robustness in complex grain noise.",
        "2. Silva et al. (2024, Wood Science): Convolutional Neural Networks (ResNet50) on macro-images. Pros: Exceptional accuracy metrics. Cons: Computationally prohibitive for edge deployment.",
        "3. Li & Wang (2023, Forests): Integration of Dilation Residual Modules (92.5% mAP). Pros: High sensitivity to micro-cracks. Cons: Greater latency compared to Nano-scale formulations.",
        "4. Kumar et al. (2023, Springer): Fusion of GLCM and LBP features with Random Forests. Pros: High feature interpretability. Cons: Scalability limits on massive datasets.",
        "5. Johansson (2023, MDPI Sensors): SVM applied to human-annotated defect parameters. Pros: Adheres to European (EN 1310) standards. Cons: Requires manual bounding box input.",
        "6. Huang et al. (2023, IEEE T-IE): 3D-CNN applied to hyperspectral spatial data (96% Acc). Pros: Excellent chemical mapping. Cons: Hardware acquisition costs economically unviable for SMEs.",
        "7. Ali et al. (2022, Expert Systems): Two-stage Faster R-CNN on MobileNetV3 (90% mAP). Pros: Optimized for embedded factory systems. Cons: Precision degradation on overlapping anomalies.",
        "8. Chen et al. (2022, Pattern Rec.): VGG16 architecture fused with classical GLCM features. Pros: Extreme resilience to illumination variance. Cons: Feature redundancy increases computational load.",
        "9. Zhou et al. (2022, Comp. in Agri.): Pixel-level mask generation using Mask R-CNN. Pros: Exact surface area quantification. Cons: Low frame rate (5 FPS) limits industrial viability.",
        "10. Ozturk et al. (2022, Sustainability): Database-driven DSS mapping material density. Pros: Maximizes supply chain sustainability. Cons: Lacks integration with real-time optical hardware."
    ]),
    ("Slide 5: Research Gap Identification", [
        "1. Systemic Fragmentation: Current methodologies isolate species classification from spatial defect detection. There is zero unified pipeline that performs both tasks consecutively.",
        "2. Opaque Grading Algorithms: Contemporary automated grading systems function as 'black boxes,' directly outputting grades without transparent mathematical justification.",
        "3. Absence of Application-Driven Heuristics: Current research concludes at the detection phase. There is a critical void in translating optical defect data into structural applicability."
    ]),
    ("Slide 6: Motivation", [
        "Technological Democratization: To provision SMEs with an economically viable, purely software-driven quality assurance tool, eliminating the need for prohibitive hardware acquisitions.",
        "Structural Safety Assurance: To mitigate the liability and hazard of furniture mechanical failure by systematically identifying and computationally rejecting timber with critical structural anomalies.",
        "Material Optimization: To champion sustainable manufacturing by ensuring lower-grade timber is algorithmically redirected to non-load-bearing, aesthetic applications, thereby minimizing bio-waste."
    ]),
    ("Slide 7: Scope of Project & Development Time Chart", [
        "System Scope: Evaluates macroscopic surface imagery of 5 commercially significant species. Detects 8 specific pathological surface defects, computes a normalized visual quality integer, and outputs computational heuristics for furniture allocation.",
        "Gantt Chart Progression:",
        "Month 1: Scientific literature collation and dataset curation.",
        "Month 2: Model training, hyperparameter optimization, and validation for Modules 1 and 2.",
        "Month 3: Development of algebraic penalty parameters and integration rules. (Current MSE Status)",
        "Month 4: Software wrapping and Streamlit UI deployment.",
        "Month 5: Comprehensive pipeline latency testing, stress testing, and final documentation."
    ]),
    ("Slide 8 & 9: Project Objectives", [
        "Objective 1: Lightweight Botanical Optimization",
        " - Gap: Silva et al. (2024) utilize computationally demanding architectures (ResNet50).",
        " - Proposed: Substituting deep networks with mathematically extractable spatial textures (GLCM/LBP) processed through SVM, retaining integrity while reducing overhead.",
        "",
        "Objective 2: Maximization of Inference Velocity",
        " - Gap: Heavy attention-driven models exhibit higher latency, rendering them sub-optimal for high-speed conveyor belts.",
        " - Proposed: Fine-tuning the ultralight YOLOv8 Nano architecture to achieve real-time bounding box generation, prioritizing frame-rate throughput.",
        "",
        "Objective 3: Algorithmic Transparency in Quality Grading",
        " - Gap: Deep learning models function as opaque classifiers giving no mathematical breakdown.",
        " - Proposed: Engineering a deterministic rule-engine calculating the total defect IoU percentage, generating transparent mathematically trackable score deductions.",
        "",
        "Objective 4: Bridging Optical Data to Mechanical Application",
        " - Gap: Decision Support Systems rely solely on static textual databases.",
        " - Proposed: Establishing a dynamic heuristic bridge that ingests the optical output (species, grade, defect ratio) to output structurally logical furniture categorization recommendations."
    ]),
    ("Slide 10: Implementation Status", [
        "Module 1 (Species Classification): 100% Finalized (Secured a 95.97% test accuracy on the validation subset).",
        "Module 2 (Defect Detection): 100% Finalized (YOLOv8n training completed; finalized weights exported successfully).",
        "Module 3 (Quality Engine): Source logic implemented; isolated script testing concluded successfully.",
        "Modules 4 & 5 (Integration): Ongoing front-end deployment into the Streamlit application framework for final pipeline cohesion."
    ]),
    ("Slide 11: Testing, Validation, & Compliance (MSE Quality Check)", [
        "Empirical Validation: Module 1 validated via standard Confusion Matrices. Module 2 validated via mAP50 criteria.",
        "Environmental & Scalability Compliance: The architecture is fundamentally modular, ensuring exceptional scalability. It actively promotes sustainable resource processing by minimizing unallocated timber waste.",
        "Safety Protocol Compliance: A strict 'Hard Rejection' algorithmic trigger instantly disqualifies critically compromised timber from structural recommendations.",
        "Security & Data Ethics: The architecture is inherently localized (edge-capable). It processes non-sensitive botanical data exclusively, guaranteeing complete compliance with privacy and data protection ethics.",
        "Economic Feasibility: Deliberately engineered to execute on standard CPU architectures, neutralizing the exorbitant costs associated with industrial GPUs."
    ]),
    ("Slide 12: Preliminary Results", [
        "Classification Resilience: The concatenated GLCM+LBP+SVM pipeline has proven highly resilient to natural organic variance, stabilizing at an accuracy above 95%.",
        "Detection Fidelity: The customized YOLOv8 model successfully delineates 8 complex anomaly classes under varying simulated operational illuminations.",
        "Logical Adherence: The heuristic integration accurately translates high-density defect area penalties into lower quality grades, reliably shifting recommendations from structural loads to purely aesthetic utility."
    ]),
    ("Slide 13: Conclusion", [
        "This research successfully synthesizes standard computer vision output with actionable, industrial application logic.",
        "By layering a robust deterministic mathematical engine over deterministic deep learning detections, the proposed multi-modular system establishes a rapid, strictly transparent, cost-feasible, and highly ethical operational standard for modern timber quality assurance."
    ]),
    ("Slide 14: Selected References", [
        "1. Zhang et al., 'YOLOv8-based Real-time Defect Detection', IEEE Access, vol. 12, 2024.",
        "2. Silva et al., 'Machine Learning-Based Wood Anatomy Identification', Wood Science, vol. 69, 2024.",
        "3. Johansson, 'Automated Quality Grading of Sawn Timber', MDPI Sensors, vol. 23, 2023.",
        "4. Kumar et al., 'Texture Analysis for Wood Classification using GLCM & LBP', Springer, 2023.",
        "5. Huang et al., 'Hyperspectral Imaging for Species Recognition', IEEE T-IE, 2023."
    ]),
    ("Slide 15: Acknowledgments", [
        "Floor Open for Academic Inquiry (Thank You)"
    ])
]

doc = Document()
# set title
title = doc.add_heading('MSE Presentation Content - Wood Analysis System', 0)
title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

for slide_title, points in slides_content:
    heading = doc.add_heading(slide_title, level=1)
    for point in points:
        p = doc.add_paragraph()
        if point.startswith(" - "):
            p.style = 'List Bullet 2'
            p.add_run(point[3:])
        elif point.strip() == "":
            pass
        else:
            p.style = 'List Bullet'
            p.add_run(point)

desktop = os.path.join(os.path.expanduser("~"), "Desktop")
save_path = os.path.join(desktop, "MSE_Presentation_Wood_Project.docx")
doc.save(save_path)
print(f"Document saved successfully to {save_path}")
