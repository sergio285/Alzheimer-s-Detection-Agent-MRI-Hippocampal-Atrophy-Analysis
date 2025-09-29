/**
 * @file Frontend script for handling MRI scan uploads and displaying analysis results.
 * @description This script manages a file upload form, sends the file to a backend
 * API for processing, and dynamically renders the results, including diagnostic
 * information and a gallery of processed images, on the web page.
 */

document.addEventListener('DOMContentLoaded', () => {
    // --- DOM Element References ---
    const form = document.getElementById('upload-form');
    const fileInput = document.getElementById('mri-file');
    const fileNameDisplay = document.getElementById('file-name');
    const submitButton = document.getElementById('submit-button');
    const loader = document.getElementById('loader');
    const resultsContainer = document.getElementById('results-container');

    // --- Constants ---
    const API_URL = '/analyze/'; // The backend endpoint for analysis.

    /**
     * Updates the file name display when a user selects a file.
     */
    fileInput.addEventListener('change', () => {
        fileNameDisplay.textContent = fileInput.files.length > 0
            ? fileInput.files[0].name
            : 'Drag & drop or click to upload your .zip file';
    });

    /**
     * Handles the form submission to upload the MRI file for analysis.
     */
    form.addEventListener('submit', async (event) => {
        event.preventDefault(); // Prevent the default form submission behavior.

        // Validate that a file has been selected.
        if (fileInput.files.length === 0) {
            alert('Please select a .zip file to analyze.');
            return;
        }

        // Prepare form data for the POST request.
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        // --- Update UI to show processing state ---
        submitButton.disabled = true;
        submitButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';
        loader.classList.remove('hidden');
        resultsContainer.classList.add('hidden');
        resultsContainer.innerHTML = ''; // Clear previous results.

        try {
            // --- API Call ---
            const response = await fetch(API_URL, {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            // Handle non-successful HTTP responses.
            if (!response.ok) {
                throw new Error(data.detail || `Error: ${response.status}`);
            }

            displayResults(data);
        } catch (error) {
            displayError(error.message);
        } finally {
            // --- Restore UI to initial state ---
            submitButton.disabled = false;
            submitButton.innerHTML = '<i class="fas fa-dna"></i> Start Analysis';
            loader.classList.add('hidden');
        }
    });

    /**
     * Renders the analysis results into the DOM.
     * @param {object} data - The analysis data received from the API.
     * @param {string} data.diagnosis - The diagnostic text.
     * @param {number} data.hippocampus_pixel_area - The calculated area of the hippocampus.
     * @param {number} data.threshold - The reference threshold area.
     * @param {string} [data.hippocampus_image_base64] - Optional base64-encoded final image.
     * @param {Object.<string, string>} [data.processing_steps] - Optional dictionary of processing steps with base64 images.
     */
    function displayResults(data) {
        // Determine the CSS class based on the diagnosis for conditional styling.
        // NOTE: This relies on the specific string from the backend API.
        const isWarning = data.diagnosis.toLowerCase().includes('potential alzheimer');
        const diagnosisClass = isWarning ? 'diagnosis-warning' : 'diagnosis-normal';
        const textClass = isWarning ? 'warning' : 'normal';

        // --- Build the main results HTML ---
        let resultsHTML = `
            <h2><i class="fas fa-notes-medical"></i> Analysis Report</h2>
            <div class="result-item"><strong>Diagnosis:</strong> <span class="${diagnosisClass}">${isWarning ? "Potential Alzheimer's" : 'Normal Size'}</span></div>
            <div class="result-item"><strong>Hippocampus Area:</strong> <span>${data.hippocampus_pixel_area.toFixed(2)} px²</span></div>
            <div class="result-item"><strong>Reference Threshold:</strong> <span>${data.threshold} px²</span></div>
            <div class="diagnosis-text ${textClass}"><p>${data.diagnosis}</p></div>
        `;

        // --- Append the final segmented image if it exists ---
        if (data.hippocampus_image_base64) {
            resultsHTML += `
                <div class="image-preview-wrapper">
                    <h3><i class="fas fa-chart-area"></i> Final Result</h3>
                    <img id="hippocampus-image-display" src="data:image/png;base64,${data.hippocampus_image_base64}" alt="Segmented Hippocampus">
                </div>
            `;
        }

        // --- Append the processing steps gallery if it exists ---
        if (data.processing_steps && Object.keys(data.processing_steps).length > 0) {
            let stepsHTML = `
                <div class="steps-gallery-wrapper">
                    <h2><i class="fas fa-cogs"></i> Processing Evolution</h2>
                    <div class="steps-gallery">
            `;
            // Sort steps alphabetically by key (e.g., "1. Step", "2. Step") to ensure correct order.
            const sortedSteps = Object.entries(data.processing_steps).sort((a, b) => a[0].localeCompare(b[0]));
            for (const [title, base64Image] of sortedSteps) {
                stepsHTML += `
                    <div class="step-card">
                        <img src="data:image/png;base64,${base64Image}" alt="${title}">
                        <div class="step-title">${title.substring(title.indexOf('.') + 2)}</div>
                    </div>
                `;
            }
            stepsHTML += '</div></div>';
            resultsHTML += stepsHTML;
        }

        // --- Inject the final HTML into the page ---
        resultsContainer.innerHTML = resultsHTML;
        resultsContainer.classList.remove('hidden');
    }

    /**
     * Displays an error message in the results container.
     * @param {string} errorMessage - The error message to display.
     */
    function displayError(errorMessage) {
        resultsContainer.innerHTML = `
            <h2 class="diagnosis-warning"><i class="fas fa-exclamation-circle"></i> Analysis Error</h2>
            <div class="diagnosis-text warning"><p>${errorMessage}</p></div>
        `;
        resultsContainer.classList.remove('hidden');
    }
});