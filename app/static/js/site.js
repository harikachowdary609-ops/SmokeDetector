const sidebar = document.getElementById("sidebar");
const menuButton = document.getElementById("menuButton");

if (sidebar && menuButton) {
  menuButton.addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });
}

const imageInput = document.getElementById("imageInput");
const fileLabel = document.getElementById("fileLabel");

if (imageInput && fileLabel) {
  imageInput.addEventListener("change", () => {
    fileLabel.textContent = imageInput.files.length
      ? imageInput.files[0].name
      : "Click to browse or drag and drop";
  });
}
