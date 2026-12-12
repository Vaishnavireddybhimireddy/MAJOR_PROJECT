import { useState } from "react";
import {
  Activity,
  BarChart3,
  Box,
  CopyCheck,
  Cpu,
  Database,
  Flame,
  GitBranch,
  History,
  PlayCircle,
  ScanLine,
  Sliders,
  Sparkles,
  Split,
} from "lucide-react";
import { AugmentationLabPage } from "./pages/AugmentationLabPage";
import { DatasetExplorerPage } from "./pages/DatasetExplorerPage";
import { DatasetSplittingPage } from "./pages/DatasetSplittingPage";
import { DuplicateAnalysisPage } from "./pages/DuplicateAnalysisPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { FeatureMapInspectorPage } from "./pages/FeatureMapInspectorPage";
import { ModelArchitecturePage } from "./pages/ModelArchitecturePage";
import { ModelEvaluationPage } from "./pages/ModelEvaluationPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PipelineExplorerPage } from "./pages/PipelineExplorerPage";
import { PredictionStudioPage } from "./pages/PredictionStudioPage";
import { PreprocessingPage } from "./pages/PreprocessingPage";
import { SegmentationLabPage } from "./pages/SegmentationLabPage";
import { TrainingDashboardPage } from "./pages/TrainingDashboardPage";

const ACTIVE_NAV = [
  { key: "overview", label: "Overview", icon: Activity },
  { key: "pipeline", label: "Pipeline Explorer", icon: GitBranch },
  { key: "dataset", label: "Dataset Explorer", icon: Database },
  { key: "duplicates", label: "Duplicate Analysis", icon: CopyCheck },
  { key: "splitting", label: "Dataset Splitting", icon: Split },
  { key: "preprocessing", label: "Preprocessing (14-Stage)", icon: Sliders },
  { key: "augmentation", label: "Augmentation Lab", icon: Sparkles },
  { key: "segmentation", label: "Segmentation Lab", icon: ScanLine },
  { key: "architecture", label: "Model Architecture", icon: Cpu },
  { key: "feature_maps", label: "Tensor & Feature Maps", icon: Box },
  { key: "training", label: "Training Dashboard", icon: PlayCircle },
  { key: "evaluation", label: "Model Evaluation", icon: BarChart3 },
  { key: "prediction", label: "Prediction & Grad-CAM", icon: Flame },
  { key: "experiments", label: "Experiment History", icon: History },
];

export function App() {
  const [activeTab, setActiveTab] = useState<string>("overview");
  const [selectedImageId, setSelectedImageId] = useState<string | null>(null);

  const handleInspectImage = (imageId: string) => {
    setSelectedImageId(imageId);
    setActiveTab("preprocessing");
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-title">Wheat Disease Research</div>
          <div className="brand-sub">9-Class Classification & Segmentation</div>
        </div>

        <div className="nav-section-label">Research Workbench</div>
        <nav className="nav-list">
          {ACTIVE_NAV.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.key}
                className={`nav-btn ${activeTab === item.key ? "active" : ""}`}
                onClick={() => setActiveTab(item.key)}
              >
                <span className="nav-btn-left">
                  <Icon size={16} />
                  <span>{item.label}</span>
                </span>
              </button>
            );
          })}
        </nav>
      </aside>

      <main className="main-content">
        {activeTab === "overview" && <OverviewPage onNavigate={setActiveTab} />}
        {activeTab === "pipeline" && <PipelineExplorerPage />}
        {activeTab === "dataset" && (
          <DatasetExplorerPage onInspectImage={handleInspectImage} />
        )}
        {activeTab === "duplicates" && <DuplicateAnalysisPage />}
        {activeTab === "splitting" && <DatasetSplittingPage />}
        {activeTab === "preprocessing" && (
          <PreprocessingPage initialImageId={selectedImageId} />
        )}
        {activeTab === "augmentation" && <AugmentationLabPage />}
        {activeTab === "segmentation" && <SegmentationLabPage />}
        {activeTab === "architecture" && <ModelArchitecturePage />}
        {activeTab === "feature_maps" && <FeatureMapInspectorPage />}
        {activeTab === "training" && <TrainingDashboardPage />}
        {activeTab === "evaluation" && <ModelEvaluationPage />}
        {activeTab === "prediction" && <PredictionStudioPage />}
        {activeTab === "experiments" && <ExperimentsPage />}
      </main>
    </div>
  );
}
