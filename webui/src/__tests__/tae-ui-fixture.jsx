// Browser regression harness, loaded only by the explicit TAE UI smoke test.
import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { LanguageProvider } from "../i18n.jsx";
import { ProgressFeedbackProvider } from "../components/ProgressFeedback.jsx";
import { NewTaskDialog } from "../components/NewTaskDialog.jsx";
import { MergePreviewPanel } from "../components/MergePreviewPanel.jsx";
import { QualityDiagnosticsView } from "../components/QualityDiagnosticsView.jsx";
import { TrainingWorkspace } from "../components/TrainingView.jsx";
import "../styles.css";
import "../components/project-workflow.css";

if (!import.meta.env.DEV) throw new Error("This fixture is available only in the test development server");

function Fixture() {
  const fixture = window.taeFixture;
  const [taskType, setTaskType] = useState(fixture.taskType ?? "train.tae");
  if (fixture.mode === "diagnostics") return <QualityDiagnosticsView workspace={{ models: fixture.models }}
    selectedModel={fixture.models[0]} onOpenCommand={(commandId, parameters) => { window.opened = { commandId, parameters }; }}
    onError={error => { window.diagnosticError = error.message; }} />;
  if (fixture.mode === "preview") return <MergePreviewPanel workspace={{ models: fixture.models }}
    selectedModel={fixture.models[0]} modelFamily="TAE" jobs={fixture.jobs}
    onOpenCommand={(commandId, parameters) => { window.opened = { commandId, parameters }; }} />;
  if (fixture.mode === "controls") return <TrainingWorkspace iteration={2} trainingState="running"
    trainingJob={{ id: "h3-test", commandId: "train.tae", state: "running", controls: ["save", "preview", "close"] }}
    pendingAction={null} savedModelState="empty" previewVersion={null} manualPreviewRefresh={0} />;
  return <NewTaskDialog open taskType={taskType} onTaskType={setTaskType} workspacePath="E:\\fixture\\workspace"
    serviceOnline commands={fixture.commands} workspace={{ models: fixture.models, taeWeights: fixture.weights }}
    telemetry={{ gpus: [{ index: 0, name: "Fixture GPU", memoryTotalMiB: 24000 }] }}
    initialStep="parameters" initialParameters={fixture.initialParameters} onClose={() => {}} onCreate={data => { window.taeSubmission = data; }}
    onPreflight={async (commandId, options) => {
      window.taePreflight = { commandId, options };
      return { resources: null, training: { initialization: fixture.initialization }, evaluation: fixture.evaluation };
    }} />;
}

createRoot(document.getElementById("root")).render(<LanguageProvider><ProgressFeedbackProvider><Fixture /></ProgressFeedbackProvider></LanguageProvider>);
