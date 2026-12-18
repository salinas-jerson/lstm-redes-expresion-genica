from modulos.librerias import *
import copy
from modulos import preparaDatos as leer 

lock = threading.Lock()

has_mps = torch.backends.mps.is_built()
device = "mps" if has_mps else "cuda" if torch.cuda.is_available() else "cpu"

# Function para control de versiones
def get_current_version(base_dir):
    version_file = os.path.join(base_dir, 'version.txt')
    if os.path.exists(version_file):
        with open(version_file, 'r') as f:
            contenido = f.read().strip()
            version = int(contenido) if contenido else None
    else:  version = 100
    return version

# Function para control de versiones
def update_version(base_dir, version):
    version_file = os.path.join(base_dir, 'version.txt')
    with open(version_file, 'w') as f:
        f.write(str(version))

# Carpetas de checkpoints y de TensorBoard, con número de versión
def carpetas_registro(base_dir, nombre):
  os.makedirs(base_dir, exist_ok=True)

  version = None
  while version == None:
      with lock:
        version = get_current_version(base_dir)
        if version != None:
            update_version(base_dir, version + 1)
  
  checkpoint_dir = os.path.join(base_dir, 'checkpoints')
  os.makedirs(checkpoint_dir, exist_ok=True)
  log_dir = os.path.join(base_dir, f'V_{version}_{nombre}')
  writer = SummaryWriter(log_dir)
  return writer, checkpoint_dir, version
  
def _detalle_persistencia(pred, true, base):
    """
    Métricas por gen y por horizonte contra la persistencia (repetir el último valor observado).
    pred, true: (N, H, G); base: (N, G) = último paso de la ventana de cada gen objetivo.
    skill = 1 - MSE_modelo / MSE_persistencia  (>0: el modelo mejora a la persistencia)
    r2    = 1 - MSE_modelo / Var(true)         (R2 propio de cada gen y horizonte, sin mezclar genes)
    """
    P = pred.astype(np.float64)
    T = true.astype(np.float64)
    B = base.astype(np.float64)[:, None, :]
    mse_m = ((P - T) ** 2).mean(axis=0)          # (H, G)
    mse_p = ((B - T) ** 2).mean(axis=0)          # (H, G)
    var_t = T.var(axis=0)                        # (H, G)
    skill = 1.0 - mse_m / np.maximum(mse_p, 1e-12)
    r2_hg = 1.0 - mse_m / np.maximum(var_t, 1e-12)
    r2_pers = 1.0 - mse_p / np.maximum(var_t, 1e-12)
    return {
        "mse_m": mse_m, "mse_p": mse_p, "skill": skill, "r2": r2_hg,
        "skill_medio": float(skill.mean()),
        "r2_gen_medio": float(r2_hg.mean()),
        "r2_pers_medio": float(r2_pers.mean()),
        "skill_h": [round(float(v), 4) for v in skill.mean(axis=1)],
        "genes_skill_pos_h": [int(v) for v in (skill > 0).sum(axis=1)],
    }


def test_val(model, data_loader, criterion, epoch, writer, grafica, numClases, limitesClass, idx_persist):
    model.eval()

    total_loss_raw, num_samples = 0.0, 0
    total_outputs, total_targets, total_last = [], [], []

    orig_reduction = getattr(criterion, "reduction", "mean")

    try:
        if hasattr(criterion, "reduction"): criterion.reduction = "mean"
        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)

                raw_loss = criterion(outputs, targets)
                batch_size = targets.size(0)
                total_loss_raw += raw_loss.item() * batch_size
                num_samples += batch_size

                total_outputs.append(outputs.detach().cpu())
                total_targets.append(targets.detach().cpu())
                total_last.append(inputs[:, -1, idx_persist].detach().cpu())

    finally:
        if hasattr(criterion, "reduction"): criterion.reduction = orig_reduction

    avg_loss = total_loss_raw / num_samples if num_samples > 0 else 0.0
    writer.add_scalar(f"Loss/{grafica}", avg_loss, epoch)

    # 1. Concatenación conservando forma original multidimensional
    pred_tensor_raw = torch.cat(total_outputs, dim=0)
    true_tensor_raw = torch.cat(total_targets, dim=0)

    # 1b. Métricas por gen y horizonte contra la persistencia (N, H, G)
    det = _detalle_persistencia(pred_tensor_raw.numpy(), true_tensor_raw.numpy(),
                                torch.cat(total_last, dim=0).numpy())
    writer.add_scalar(f"{grafica}/Skill_vs_persistencia", det["skill_medio"], epoch)
    writer.add_scalar(f"{grafica}/R2_por_gen_medio", det["r2_gen_medio"], epoch)
    for h, v in enumerate(det["skill_h"]):
        writer.add_scalar(f"{grafica}/Skill_h{h + 1}", v, epoch)

    # 2. Discretización con las dimensiones multidimensionales requeridas
    disc_tgt = leer.discretize_outputs(true_tensor_raw, limitesClass)
    disc_out = leer.discretize_outputs(pred_tensor_raw, limitesClass)

    if isinstance(disc_tgt, torch.Tensor): disc_tgt = disc_tgt.numpy()
    if isinstance(disc_out, torch.Tensor): disc_out = disc_out.numpy()

    # 3. Aplanar absolutamente todo a 1D para homologar dimensiones
    pred = pred_tensor_raw.flatten().numpy()
    true = true_tensor_raw.flatten().numpy()
    disc_tgt = disc_tgt.flatten()
    disc_out = disc_out.flatten()

    # Mapeo a índices (0, 1, 2): discretize_outputs siempre devuelve {-1, 0, 1}, así que el
    # desplazamiento es fijo. (Antes solo se desplazaba si aparecía algún -1 y, si no, la clase 0
    # se contaba en la columna de -1.)
    all_labels_disc = (disc_tgt + 1).astype(int)
    all_preds_disc = (disc_out + 1).astype(int)

    # --- Métricas Continuas Globales ---
    mse = np.mean((pred - true) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(pred - true))

    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot != 0 else 0.0

    std_pred = np.std(pred)
    std_true = np.std(true)

    if len(pred) > 1 and std_pred > 1e-8 and std_true > 1e-8:
        pearson_corr = float(np.corrcoef(pred, true)[0, 1])
    else:
        pearson_corr = 0.0

    writer.add_scalar(f"{grafica}/MSE_Global", mse, epoch)
    writer.add_scalar(f"{grafica}/MAE_Global", mae, epoch)
    writer.add_scalar(f"{grafica}/RMSE_Global", rmse, epoch)
    writer.add_scalar(f"{grafica}/R2_Global", r2, epoch)
    writer.add_scalar(f"{grafica}/Pearson_r", pearson_corr, epoch)

    # --- Métricas Continuas Estratificadas (Evaluación del Desbalance) ---
    labels_arr = np.array(all_labels_disc)
    nombres_rangos = ["Sub_25%", "Normal_60%", "Sobre_15%"]

    class_maes, class_mses = [], []

    for c_idx in range(numClases):
        mask = (labels_arr == c_idx)
        if np.sum(mask) > 0:
            c_name = nombres_rangos[c_idx] if c_idx < len(nombres_rangos) else f"Rango_{c_idx}"
            c_mse = float(np.mean((pred[mask] - true[mask]) ** 2))
            c_mae = float(np.mean(np.abs(pred[mask] - true[mask])))

            class_mses.append(c_mse)
            class_maes.append(c_mae)

            writer.add_scalar(f"{grafica}/MSE_{c_name}", c_mse, epoch)
            writer.add_scalar(f"{grafica}/MAE_{c_name}", c_mae, epoch)

    # Evaluación desponderada equitativa por clase (Sin sesgo de la clase mayoritaria)
    macro_mae = float(np.mean(class_maes)) if class_maes else mae
    macro_mse = float(np.mean(class_mses)) if class_mses else mse
    writer.add_scalar(f"{grafica}/MAE_Macro", macro_mae, epoch)
    writer.add_scalar(f"{grafica}/MSE_Macro", macro_mse, epoch)

    cm = confusion_matrix(all_labels_disc, all_preds_disc, labels=list(range(numClases))).flatten().tolist()

    return avg_loss, cm, mse, mae, r2, rmse, pearson_corr, det


def resumen_cm(cm):
    """cm aplanada (3x3: real x predicho, clases baja/normal/alta) -> (exactitud, F1 macro)."""
    m = np.asarray(cm, dtype=np.float64).reshape(int(round(len(cm) ** 0.5)), -1)
    tp = np.diag(m)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(tp.sum() / max(m.sum(), 1)), float(f1.mean())


def texto_cm(cm, sangria):
    """Matriz de confusión de los estados en % por fila (cada fila = estado real)."""
    m = np.asarray(cm, dtype=np.float64).reshape(3, 3)
    p = 100 * m / np.maximum(m.sum(1, keepdims=True), 1)
    nom = ["baja  ", "normal", "alta  "]
    filas = [f"{sangria}  real {nom[i]} -> pred  baja {p[i, 0]:5.1f}%  normal {p[i, 1]:5.1f}%  alta {p[i, 2]:5.1f}%"
             for i in range(3)]
    return "\n".join(filas)


def _guardar_detalle(ruta_csv, idx_persist, detalles):
    """Guarda MSE modelo / persistencia, skill y R2 por (partición, horizonte, gen)."""
    filas = []
    for particion, det in detalles.items():
        H, G = det["skill"].shape
        for h in range(H):
            for k in range(G):
                filas.append((particion, h + 1, idx_persist[k], det["mse_m"][h, k],
                              det["mse_p"][h, k], det["skill"][h, k], det["r2"][h, k]))
    if filas:
        pd.DataFrame(filas, columns=["particion", "horizonte", "gen", "mse_modelo",
                                     "mse_persistencia", "skill", "r2"]).to_csv(ruta_csv, index=False)


# (opcional) Programador de la tasa de aprendizaje: si no es None, (factor, paciencia_lr[, fracción mínima]). La tasa se multiplica por
# `factor` cuando el criterio de la mejor época no mejora en `paciencia_lr` épocas (ReduceLROnPlateau). None = tasa fija
# (protocolo del AG, de las semillas y de la validación).
PLATEAU_LR = None


def traiModel(dataloader, val_loader, test_loader, model, num_epochs, ruta, criterion, numClases, optimizer,
              nombre, limitesClass, idx_persist, paciencia=None, etiqueta="",
              cada=20, clave_reanudar=None):
  """
  Entrena y devuelve las métricas de la MEJOR época de validación (no de la última).
  - Criterio de mejor época: skill medio vs persistencia en val.
  - paciencia: épocas sin mejora antes de detener (None = sin early stopping).
  - El test se evalúa una sola vez, al final, con el modelo de la mejor época.
  - etiqueta: prefijo de cada línea del log (p. ej. "[g03 i2] ") para distinguir individuos en paralelo.
  - cada: imprime el progreso cada `cada` épocas.
  - clave_reanudar: si se da, cada `cada` épocas guarda el estado completo en <ruta>/en_curso/<clave>.pth
    (modelo, optimizador, mejor época y su estado, contador de paciencia, programador); si el proceso se corta,
    al volver a entrenar el mismo individuo se retoma desde ahí. El archivo se borra al terminar.
  Devuelve además (al final) el detalle inicial en val y test: el modelo antes de entrenar
  (para VARSigmoide + red, la base VARSigmoide sola).
  """
  def log(m):                     # una sola escritura por línea: no se mezclan los hilos
      sys.stdout.write(f"{etiqueta}{m}\n"); sys.stdout.flush()
  writer, checkpoint_dir, version = carpetas_registro(ruta, nombre)
  start_epoch = 0
  model.to(device)
  mejor_score, mejor_epoch, mejor_estado = -np.inf, start_epoch, None
  sin_mejora = 0
  programador = None
  if PLATEAU_LR is not None:
      min_lr = optimizer.param_groups[0]["lr"] * PLATEAU_LR[2] if len(PLATEAU_LR) > 2 else 0.0
      programador = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=PLATEAU_LR[0],
                                                               patience=PLATEAU_LR[1], min_lr=min_lr)
  # Evaluación antes de entrenar: si el modelo ya viene inicializado (p. ej. VAR / ridge), el
  # entrenamiento nunca puede devolver algo peor que la inicialización.
  _, _, _, _, _, _, _, det0 = test_val(model, val_loader, criterion, start_epoch, writer, 'ValInicial',
                                       numClases, limitesClass, idx_persist)
  model_inicial = copy.deepcopy(model)
  mejor_score, mejor_estado = det0["skill_medio"], copy.deepcopy(model.state_dict())
  mejor_epoch = start_epoch - 1
  log(f"época   0 | skill val {det0['skill_medio']:.4f} = punto de partida (VARSigmoide sin red); "
      f"debe SUBIR. Se registra cada {cada} épocas")
  ruta_rean = os.path.join(ruta, "en_curso", f"{clave_reanudar}.pth") if clave_reanudar else None
  if ruta_rean and os.path.exists(ruta_rean):
      ck = torch.load(ruta_rean, map_location=device, weights_only=False)
      model.load_state_dict(ck["modelo"]); optimizer.load_state_dict(ck["optimizador"])
      start_epoch, sin_mejora = ck["epoca"] + 1, ck["sin_mejora"]
      mejor_score, mejor_epoch, mejor_estado = ck["mejor_score"], ck["mejor_epoch"], ck["mejor_estado"]
      if programador is not None and ck.get("programador"):
          programador.load_state_dict(ck["programador"])
      log(f"reanudado desde la época {start_epoch} (mejor {mejor_score:.4f} en ép. {mejor_epoch + 1})")
  for epoch in range(start_epoch, num_epochs):
      model.train()
      running_loss, num_samples = 0.0, 0
      for batch_x, batch_y in dataloader:                           # *** paralelizar
          batch_x, batch_y = batch_x.to(device), batch_y.to(device)

          optimizer.zero_grad()
          outputs = model(batch_x)
          loss = criterion(outputs, batch_y)

          loss.backward()
          torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
          optimizer.step()

          batch_size = batch_y.size(0)
          running_loss += loss.item() * batch_size
          num_samples += batch_size

      avg_train_loss = running_loss / num_samples if num_samples > 0 else 0.0
      writer.add_scalar('Loss/train', avg_train_loss, epoch)

      avg_val_loss, val_cm, val_mse, val_mae, val_r2, val_rmse, val_pearson, det_val = test_val(
            model, val_loader, criterion, epoch, writer, 'Val', numClases, limitesClass, idx_persist)

      score = det_val["skill_medio"]
      if score > mejor_score:
          mejor_score, mejor_epoch = score, epoch
          mejor_estado = copy.deepcopy(model.state_dict())
          sin_mejora = 0
      else:
          sin_mejora += 1
      if programador is not None:
          lr_antes = optimizer.param_groups[0]["lr"]
          programador.step(score)
          if optimizer.param_groups[0]["lr"] < lr_antes:
              log(f"época {epoch + 1:3d} | tasa de aprendizaje {lr_antes:.2e} -> {optimizer.param_groups[0]['lr']:.2e}")

      if (epoch + 1) % cada == 0 or (epoch + 1) == num_epochs:
          for name, param in model.named_parameters():
            writer.add_histogram(name, param, epoch)
          acc, f1 = resumen_cm(val_cm)
          txt_det = (f" | skill val {det_val['skill_medio']:.4f} (mejor {mejor_score:.4f} en ép. {mejor_epoch + 1},"
                     f" {mejor_score - det0['skill_medio']:+.4f} sobre la base)")
          log(f"época {epoch + 1:3d}{txt_det} | estados val: exactitud {acc:.3f} F1 {f1:.3f}"
              f" | loss tr {avg_train_loss:.4f} vl {avg_val_loss:.4f}")

      if ruta_rean and (epoch + 1) % cada == 0 and (epoch + 1) < num_epochs:
          try:                    # escritura atómica: un corte a mitad no deja un archivo dañado
              os.makedirs(os.path.dirname(ruta_rean), exist_ok=True)
              torch.save({"epoca": epoch, "modelo": model.state_dict(), "optimizador": optimizer.state_dict(),
                          "mejor_score": mejor_score, "mejor_epoch": mejor_epoch, "mejor_estado": mejor_estado,
                          "sin_mejora": sin_mejora,
                          "programador": programador.state_dict() if programador is not None else None},
                         ruta_rean + ".tmp")
              os.replace(ruta_rean + ".tmp", ruta_rean)
          except OSError as e:    # p. ej. disco lleno: se sigue entrenando sin punto de reanudación
              log(f"aviso: no se pudo guardar el punto de reanudación ({e})")

      if paciencia is not None and sin_mejora >= paciencia:
          log(f"parada temprana en la época {epoch + 1} ({paciencia} sin mejora)")
          break

  # Restaurar la mejor época y evaluar val + test con ese modelo
  if mejor_estado is not None:
      model.load_state_dict(mejor_estado)
  avg_val_loss, val_cm, val_mse, val_mae, val_r2, val_rmse, val_pearson, det_val = test_val(
        model, val_loader, criterion, mejor_epoch, writer, 'ValMejor', numClases, limitesClass, idx_persist)
  avg_test_loss, test_cm, test_mse, test_mae, test_r2, test_rmse, test_pearson, det_test = test_val(
        model, test_loader, criterion, mejor_epoch, writer, 'Test', numClases, limitesClass, idx_persist)
  _, _, _, _, _, _, _, det0_test = test_val(model_inicial, test_loader, criterion, mejor_epoch, writer,
                                            'TestInicial', numClases, limitesClass, idx_persist)

  ruta_csv = os.path.join(ruta, f"detalle_V{version}.csv")
  _guardar_detalle(ruta_csv, list(idx_persist), {"val": det_val, "test": det_test})

  checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{mejor_epoch + 1}_{version}.pth')
  torch.save({ 'epoch': mejor_epoch,                    # Se guarda el modelo de la mejor época
               'model_state_dict': model.state_dict(),
               'optimizer_state_dict': optimizer.state_dict(),
               'loss': loss.item() if 'loss' in locals() else float('nan'),
               }, checkpoint_path)
  writer.close() # Close the writer
  if ruta_rean and os.path.exists(ruta_rean):
      os.remove(ruta_rean)
  return (avg_train_loss, avg_val_loss, avg_test_loss,
        val_r2, val_mae, val_pearson,
        test_r2, test_mae, test_pearson, test_cm,
        det_val, det_test, mejor_epoch, det0, det0_test)
