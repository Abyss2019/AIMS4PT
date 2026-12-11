(function () {
  const pool = document.querySelector('.candidate-pool');
  if (pool) {
    const boxes = [...pool.querySelectorAll('input[type="checkbox"]')];
    const selectAll = pool.querySelector('[data-select-all]');
    function updateSelection() {
      const selected = new Set(boxes.filter(box => box.checked).map(box => box.value));
      pool.querySelector('output').textContent = selected.size + ' of ' + boxes.length + ' selected';
      selectAll.disabled = selected.size === boxes.length;
      pool.closest('form').querySelectorAll('[data-studies]').forEach(button => {
        button.disabled = !button.dataset.studies.split(' ').some(key => selected.has(key));
      });
    }
    pool.addEventListener('change', updateSelection);
    selectAll.addEventListener('click', () => {
      boxes.forEach(box => { box.checked = true; });
      updateSelection();
    });
    updateSelection();
  }

  function disableSubmitButtons(form, submitter) {
    form.querySelectorAll('button[type="submit"]').forEach(function (button) {
      button.disabled = true;
      button.classList.add('disabled');
      button.setAttribute('aria-disabled', 'true');
    });

    if (submitter && submitter.dataset.loadingText) {
      submitter.dataset.originalText = submitter.textContent.trim();
      submitter.textContent = submitter.dataset.loadingText;
    }
  }

  document.querySelectorAll('[data-loading-form]').forEach(function (form) {
    form.addEventListener('submit', function (event) {
      var submitter = event.submitter;

      window.setTimeout(function () {
        disableSubmitButtons(form, submitter);
      }, 0);
    });
  });
})();
