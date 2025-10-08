import React, { useState } from 'react';
import { Upload, Brain, Download, FileText, Activity } from 'lucide-react';

// Header Component
const Header = () => {
  return (
    <header className="bg-gradient-to-r from-blue-600 to-blue-800 text-white shadow-lg">
      <div className="container mx-auto px-4 py-6">
        <div className="flex items-center space-x-3">
          <Brain className="w-10 h-10" />
          <div>
            <h1 className="text-3xl font-bold">BrainSeg AI</h1>
            <p className="text-blue-100 text-sm">Brain MRI Segmentation Platform</p>
          </div>
        </div>
      </div>
    </header>
  );
};

// Upload Component
const UploadComponent = ({ onStartSegmentation, isProcessing }) => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      // This is a safety check, button should be disabled anyway
      return;
    }
    
    // Trigger the "processing" state in the main App component
    onStartSegmentation(selectedFile);
  };

  return (
    <div className="max-w-4xl mx-auto">
      <div className="bg-white rounded-lg shadow-xl p-8 mb-6">
        <h2 className="text-2xl font-bold text-gray-800 mb-4">Upload Brain MRI Scan</h2>
        <p className="text-gray-600 mb-6">
          Upload your brain MRI scan in NIfTI format (.nii.gz) for automated segmentation using deep learning.
        </p>

        <div
          className={`relative border-3 border-dashed rounded-xl p-12 text-center transition-all ${
            dragActive
              ? 'border-blue-500 bg-blue-50'
              : 'border-gray-300 bg-gray-50 hover:border-gray-400'
          } ${isProcessing ? 'opacity-50 pointer-events-none' : ''}`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
        >
          <input
            type="file"
            id="file-upload"
            className="hidden"
            accept=".nii.gz,.nii"
            onChange={handleFileChange}
            disabled={isProcessing}
          />
          
          <Upload className="w-16 h-16 mx-auto mb-4 text-blue-500" />
          
          <label htmlFor="file-upload" className="cursor-pointer">
            <span className="text-lg font-semibold text-gray-700 block mb-2">
              Drag and drop your file here
            </span>
            <span className="text-gray-500 block mb-4">or</span>
            <span className="inline-block bg-blue-600 text-white px-6 py-3 rounded-lg hover:bg-blue-700 transition-colors font-medium">
              Browse Files
            </span>
          </label>
          
          <p className="text-sm text-gray-500 mt-4">
            Supported format: <span className="font-semibold">.nii.gz</span> (NIfTI compressed)
          </p>
        </div>
          
        {selectedFile && (
          <div className="mt-6 bg-blue-50 border border-blue-200 rounded-lg p-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center space-x-3">
                <FileText className="w-6 h-6 text-blue-600" />
                <div>
                  <p className="font-medium text-gray-800">{selectedFile.name}</p>
                  <p className="text-sm text-gray-500">
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                  </p>
                </div>
              </div>
              
              {!isProcessing && (
                <button
                  onClick={() => setSelectedFile(null)}
                  className="text-red-600 hover:text-red-700 font-medium text-sm"
                >
                  Remove
                </button>
              )}
            </div>
          </div>
        )}

        {selectedFile && !isProcessing && (
          <button
            onClick={handleSubmit}
            className="w-full mt-6 bg-gradient-to-r from-blue-600 to-blue-700 text-white py-4 rounded-lg font-semibold text-lg hover:from-blue-700 hover:to-blue-800 transition-all shadow-lg hover:shadow-xl"
          >
            Start Segmentation
          </button>
        )}

        {isProcessing && (
          <div className="mt-6 text-center">
            <div className="inline-block animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mb-4"></div>
            <p className="text-lg font-medium text-gray-700">Processing scan...</p>
            <p className="text-sm text-gray-500 mt-2">This may take a moment. Please wait.</p>
          </div>
        )}
      </div>

      <div className="bg-blue-50 border border-blue-200 rounded-lg p-6">
        <h3 className="font-semibold text-gray-800 mb-3 flex items-center">
          <Activity className="w-5 h-5 mr-2 text-blue-600" />
          What happens next?
        </h3>
        <ul className="space-y-2 text-sm text-gray-600">
          <li className="flex items-start">
            <span className="font-bold text-blue-600 mr-2">1.</span>
            <span>Your MRI scan will be processed using state-of-the-art deep learning models</span>
          </li>
          <li className="flex items-start">
            <span className="font-bold text-blue-600 mr-2">2.</span>
            <span>Brain structures will be automatically identified and segmented</span>
          </li>
          <li className="flex items-start">
            <span className="font-bold text-blue-600 mr-2">3.</span>
            <span>Volumetric measurements and visualization will be generated</span>
          </li>
        </ul>
      </div>
    </div>
  );
};

// Results Viewer Component
// Results Viewer Component
const ResultsViewer = ({ results, onReset }) => {
  // The backend server URL
  const API_URL = 'http://localhost:5000';

  // These functions create the full download URLs
  const getDownloadUrl = (filename) => `${API_URL}/outputs/${filename}`;
  
  // Note: We don't have a visualization image from the backend yet,
  // so we will keep the placeholder for now.
  const imageUrl = 'https://via.placeholder.com/600x400/1e40af/ffffff?text=Segmentation+Complete';

  return (
    <div className="max-w-6xl mx-auto">
      <div className="bg-white rounded-lg shadow-xl p-8 mb-6">
        <div className="flex justify-between items-center mb-6">
          <h2 className="text-2xl font-bold text-gray-800">Segmentation Results</h2>
          <div className="flex space-x-3">
            {/* Link to download the segmentation file */}
            <a
              href={getDownloadUrl(results.segmentation_file)}
              download
              className="flex items-center space-x-2 bg-green-600 text-white px-5 py-2 rounded-lg hover:bg-green-700 transition-colors font-medium"
            >
              <Download className="w-5 h-5" />
              <span>Download Segmentation</span>
            </a>
            {/* Link to download the volumes CSV file */}
            <a
              href={getDownloadUrl(results.volumes_file)}
              download
              className="flex items-center space-x-2 bg-green-600 text-white px-5 py-2 rounded-lg hover:bg-green-700 transition-colors font-medium"
            >
              <FileText className="w-5 h-5" />
              <span>Download Volumes</span>
            </a>
            <button
              onClick={onReset}
              className="flex items-center space-x-2 bg-blue-600 text-white px-5 py-2 rounded-lg hover:bg-blue-700 transition-colors font-medium"
            >
              <Upload className="w-5 h-5" />
              <span>New Scan</span>
            </button>
          </div>
        </div>

        <div className="text-center bg-gray-100 rounded-lg p-4 border-2 border-gray-300">
          <p className="text-sm text-gray-600 mt-4">
            Segmentation complete. Use the download buttons to get your results.
          </p>
        </div>
      </div>

      <div className="bg-green-50 border border-green-200 rounded-lg p-6">
        <h3 className="font-semibold text-gray-800 mb-2">✓ Success</h3>
        <p className="text-sm text-gray-600">
          Your brain MRI has been successfully processed. You can now download the segmentation mask
          and volumetric data.
        </p>
      </div>
    </div>
  );
};

// Footer Component
const Footer = () => {
  return (
    <footer className="bg-gray-800 text-gray-300 mt-12">
      <div className="container mx-auto px-4 py-8">
        <div className="text-center">
          <p className="text-sm">
            © 2025 SynthSeg AI - Advanced Brain MRI Segmentation Platform
          </p>
          <p className="text-xs mt-2 text-gray-400">
            Powered by deep learning • For research and clinical applications
          </p>
        </div>
      </div>
    </footer>
  );
};

// Main App Component
// Main App Component
const App = () => {
  // App can be in one of four states: 'upload', 'processing', 'results', or 'error'
  const [appState, setAppState] = useState('upload');
  const [results, setResults] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');

  const handleStartSegmentation = async (file) => {
    setAppState('processing');
    setErrorMessage(''); // Clear any previous errors

    const formData = new FormData();
    formData.append('mri_file', file);

    try {
      // Make the actual API call to the Flask backend
      const response = await fetch('http://localhost:5000/segment', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        // If the server returns an error, parse it and throw an error
        const errorData = await response.json();
        throw new Error(errorData.details || 'Segmentation failed on the server.');
      }

      // If successful, store the results and change the state
      const resultData = await response.json();
      setResults(resultData);
      setAppState('results');

    } catch (error) {
      // Handle network errors or errors thrown from the server response
      const message = error instanceof Error ? error.message : "An unknown network error occurred.";
      console.error("Segmentation error:", message);
      setErrorMessage(message);
      setAppState('error'); // Go to an error state
    }
  };

  const handleReset = () => {
    setAppState('upload');
    setResults(null);
    setErrorMessage('');
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-50 to-blue-50 flex flex-col">
      <Header />
      
      <main className="flex-grow container mx-auto px-4 py-8">
        {appState === 'error' && (
          <div className="max-w-4xl mx-auto bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded-lg relative" role="alert">
            <strong className="font-bold">Error: </strong>
            <span className="block sm:inline">{errorMessage}</span>
            <button
              onClick={handleReset}
              className="mt-4 bg-red-600 text-white font-bold py-2 px-4 rounded"
            >
              Try Again
            </button>
          </div>
        )}
        
        {(appState === 'upload' || appState === 'processing') && (
          <UploadComponent
            onStartSegmentation={handleStartSegmentation}
            isProcessing={appState === 'processing'}
          />
        )}

        {appState === 'results' && results && (
          <ResultsViewer results={results} onReset={handleReset} />
        )}
      </main>
      
      <Footer />
    </div>
  );
};
export default App;