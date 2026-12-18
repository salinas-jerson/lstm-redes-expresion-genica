import numpy as np
import random
from modulos import preparaDatos as leer 
from modulos import modules as tra
from modulos.librerias import *

import json
import glob

def _linea(texto, flush=True):
    """print de una sola escritura (los individuos en paralelo no mezclan sus líneas)."""
    sys.stdout.write(texto + "\n"); sys.stdout.flush()


class PerdidaEscalada(nn.Module):
    """Pérdida sobre el error dividido por una escala por salida (H, G): todas las salidas pesan igual.
    Para modelos que corrigen el residuo de una base (VARSigmoideLSTM/MLP): sin esto los gradientes se
    achican por (desviación del residuo)^2 ~ 1e-4 y la red no aprende."""
    def __init__(self, base, escala):
        super().__init__()
        self.base, self.escala = base, escala
    @property
    def reduction(self):
        return self.base.reduction
    @reduction.setter
    def reduction(self, valor):
        self.base.reduction = valor
    def forward(self, pred, real):
        return self.base(pred / self.escala, real / self.escala)


class GA_LSTM:
    def __init__(self, cromosoma,n_CantGenerations, n_individuals, n_selection, data, ts_tamano,num_epochs, ruta, modelos, limiTarget, genes_objetivo, numClases,multiple,
        paciencia=None,
        ventana_fija=20,
        eps_cero=1e-9,
        vl_size=0.2,
        individuos_iniciales=None,
        n_paralelo=1,
        paciencia_ag=None,
        mejora_min=5e-4,
        pasos_h=None,
        genes_log=(),
        etiqueta_modelo="",
    ):
        self.cromosoma = cromosoma
        self.n_individuals = n_individuals
        self.n_selection = n_selection
        self.mejoresInd = []
        self.CantPoblacion = n_CantGenerations
        self.data = data
        self.test_tamano = ts_tamano
        self.num_epochs = num_epochs
        self.ruta = ruta
        self.modelos = modelos
        self.limitesClass = limiTarget
        self.numClases = numClases
        self.genes_objetivo = genes_objetivo
        self.multiplo = multiple
        self.paciencia = paciencia
        # ventana_fija: los datos se preparan UNA vez con esta ventana y el gen 0 del cromosoma pasa a ser
        # los pasos que ve la red (modelo con argumento `pasos`, p. ej. VARSigmoideLSTM). Datos en caché.
        self.ventana_fija = ventana_fija
        self.eps_cero = eps_cero              # pseudoconteo del log2 (1e-3 si hay ceros exactos)
        self.vl_size = vl_size                # fracción de validación
        self.individuos_iniciales = individuos_iniciales or []   # individuos que se agregan a la 1a generación
        self._cache_prep = {}
        self.n_paralelo = n_paralelo          # individuos entrenados a la vez (comparten datos y base en caché)
        self._lock_datos = threading.Lock()   # la preparación de datos y la base se calculan una sola vez
        # parada del AG: se detiene cuando el mejor skill val global no mejora en `mejora_min` durante
        # `paciencia_ag` generaciones seguidas (None: corre las CantPoblacion generaciones)
        self.paciencia_ag = paciencia_ag
        self.mejora_min = mejora_min
        self._lock_reg = threading.Lock()     # escritura de historial.csv / Res_regrs.txt desde los hilos
        self._gen = 1
        self._k0 = 0                          # numeración de individuos al completar una generación cortada
        self._resultados = []                 # (desempeño, individuo) de todas las generaciones
        self._evaluados = set()               # individuos ya entrenados (no se repiten)
        # pasos_h: pasos futuros que se predicen (p. ej. (1, 5, 10, 20, 30)) en lugar de 1..horizonte del
        # gen 1 (estudio de horizonte: la salida tiene len(pasos_h) pasos y los datos llegan a max(pasos_h))
        self.pasos_h = tuple(pasos_h) if pasos_h else None
        # genes que se muestrean en escala logarítmica (p. ej. learning rate y weight decay): uniforme en
        # log10 entre sus límites; el cruce por promedio usa la media geométrica
        self.genes_log = set(genes_log)
        # prefijo del modelo en el log ("LSTM ", "MLP ") cuando corren dos AG a la vez
        self.tag = etiqueta_modelo

    def compartir_datos(self, otro):
        """Usa los mismos datos preparados (y por lo tanto la misma base VARSigmoide en caché) que `otro`:
        dos AG en el mismo proceso (p. ej. LSTM y MLP) sin duplicar el df ni las ventanas en memoria."""
        self._cache_prep, self._lock_datos = otro._cache_prep, otro._lock_datos
    def muestrear_gen(self, idx):
      lo, hi = self.cromosoma[idx]
      if not isinstance(lo, float):
          return np.random.randint(lo, hi + 1)
      if idx in self.genes_log:
          return float(10 ** np.random.uniform(np.log10(lo), np.log10(hi)))
      return np.random.uniform(lo, hi)

    def create_individual(self):
      return [self.muestrear_gen(k) for k in range(len(self.cromosoma))]

    def create_population(self):
        return [self.create_individual() for _ in range(self.n_individuals)]

    def _preparar(self, ventana_ind, output_target):
        """Datos del individuo (en caché cuando la ventana es fija). Devuelve (datasets, límites, params_train)."""
        clave_prep = (ventana_ind, output_target, getattr(self, "n_train", None))
        if clave_prep in self._cache_prep:          # misma ventana/horizonte: mismos datos
            prep = self._cache_prep[clave_prep]
        else:
            prep = leer.preparar_datos(
                self.data, ventana_ind, max(self.pasos_h) if self.pasos_h else output_target,
                ts_tamano=self.test_tamano, genes_objetivo=self.genes_objetivo,
                vl_size=self.vl_size, eps_cero=self.eps_cero, dtype=np.float32, pasos_h=self.pasos_h,
                n_train=getattr(self, "n_train", None))
        self._cache_prep.clear()                   # en el mismo dict: puede estar compartido con otro AG
        self._cache_prep[clave_prep] = prep
        return prep["datasets"], prep["limites_objetivo"], prep["params_train"]

    def fitnes(self,population):
        def get_lossFunction(index, default, beta):
           """Gen 7: 0 MSE, 1 Smooth L1 (gen 9: beta por defecto o el del gen 10)."""
           if index == 0:
              return nn.MSELoss()
           return nn.SmoothL1Loss() if default == 0 else nn.SmoothL1Loss(beta=beta)
        
        def runModel(k_ind):
            k, individuo = k_ind
            t0 = time.time()
            pasos = individuo[0]
            ventana_ind = self.ventana_fija
            output_target = len(self.pasos_h) if self.pasos_h else individuo[1]   # pasos de salida
            critLoss = individuo[7] # loss

            with self._lock_datos:
                (tr, ytr), (vl, yvl), (ts, yts) = (datos_ind := self._preparar(ventana_ind, output_target))[0]
            limites_activos, params_train = datos_ind[1], datos_ind[2]
            a_tensor = lambda a: (torch.from_numpy(a) if leer.VENTANAS_VISTA and a.dtype == np.float32   # vista: sin copia
                                  else torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))  # sin copia si ya es float32
            x_train, y_train = a_tensor(tr), a_tensor(ytr)
            x_test, y_test = a_tensor(ts), a_tensor(yts)
            x_val, y_val = a_tensor(vl), a_tensor(yvl)
            
            ventana = x_train.shape[1]
            input_size = x_train.shape[2]
            
            output_size = len(self.genes_objetivo)
            batch_size = individuo[8]
            k = k + self._k0
            etiqueta = f"[{self.tag}g{self._gen:02d} i{k + 1}] "
            nombre = f"g{self._gen:02d}_i{k + 1}_" + self.describir(individuo)   # run de TensorBoard
            _linea(f"{etiqueta}inicio    | Ind{self.formato_ind(individuo)}", flush=True)
            clave = "ind_" + "_".join(f"{v:.10g}" for v in list(individuo)[:10])   # mismo individuo, mismo archivo
            # cromosoma exacto junto al punto de reanudación: si el proceso se corta, runAG lo repone solo
            ruta_json = os.path.join(self.ruta, "en_curso", clave + ".json")
            try:
                os.makedirs(os.path.dirname(ruta_json), exist_ok=True)
                with open(ruta_json, "w") as fh:
                    json.dump({"generacion": self._gen, "individuo": [float(v) if isinstance(v, float) else v
                                                                      for v in list(individuo)]}, fh)
            except OSError:
                pass
            model = self.modelos[0]
            model = model(input_size=input_size, hidden_size=individuo[2]*self.multiplo,
                        output_timesteps = output_target ,num_features=output_size, critLoss=critLoss, numClases = self.numClases, ventana = ventana, batch_size = batch_size, ruta = self.ruta, pasos=pasos)
            if hasattr(model, "inicializar_desde_datos"):  # p. ej. VARSigmoideLSTM: base cerrada ajustada en train
                with self._lock_datos:
                    model.inicializar_desde_datos(tr, ytr, vl, yvl, params_train=params_train)
                    if hasattr(model, "componentes"):
                        self._referencias(model, (x_val, y_val), (x_test, y_test))
            optimizer = optim.Adam(model.parameters(), lr=individuo[3],betas=(individuo[4], individuo[5]), weight_decay=individuo[6])            
            default = individuo[9]   # Smooth L1: 0 beta por defecto, 1 beta del gen 10
            if default == 0 or critLoss == 0:   # el gen 10 no se usa: se normaliza para no repetir individuos
               individuo[10] = 0.500001
            criterion = get_lossFunction(critLoss, default, individuo[10])
            if getattr(model, "escala_salida", None) is not None:
                criterion = PerdidaEscalada(criterion, model.escala_salida().view(output_target, output_size))
             
            val_dataset = TensorDataset(x_val, y_val)            
            train_dataset = TensorDataset(x_train, y_train)
            test_dataset = TensorDataset(x_test, y_test)   
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            
            # Índices (columnas del df) de los genes objetivo: para la persistencia x[:, -1, idx]
            idx_persist = list(self.genes_objetivo)
            (avg_train_loss, avg_val_loss, avg_test_loss,
                val_r2, val_mae, val_pearson,
                test_r2, test_mae, test_pearson,
                cm_test, det_val, det_test, mejor_epoch, det0_val, det0_test) = tra.traiModel(train_loader,val_loader,test_loader, model, self.num_epochs, self.ruta,
                    criterion, self.numClases, optimizer, nombre, limites_activos,
                    idx_persist=idx_persist, paciencia=self.paciencia,
                    etiqueta=etiqueta, clave_reanudar=clave)
            if os.path.exists(ruta_json):
                os.remove(ruta_json)
            # Fitness: mejora sobre la persistencia (media por gen y horizonte) y R2 por gen.
            # El R2 global aplanado ya no se usa porque se infla con la diferencia de nivel entre genes.
            maximizar = [det_val["skill_medio"], det_val["r2_gen_medio"]]
            minimizar = [float(avg_val_loss), float(val_mae)]
            metricas_extra = [float(avg_train_loss), float(avg_test_loss), float(test_r2), float(test_mae), float(test_pearson),
                              det_test["skill_medio"], det_val["skill_h"], det_val["genes_skill_pos_h"],
                              det_test["skill_h"], det_test["genes_skill_pos_h"],
                              int(mejor_epoch) + 1, cm_test]
            minutos = (time.time() - t0) / 60
            acc_t, f1_t = tra.resumen_cm(cm_test)
            _linea(f"{etiqueta}FIN       | skill val {det_val['skill_medio']:.4f} (base {det0_val['skill_medio']:.4f}, "
                   f"{det_val['skill_medio'] - det0_val['skill_medio']:+.4f}) | test {det_test['skill_medio']:.4f}"
                   f" | R2 gen test {det_test['r2_gen_medio']:.4f} | estados test: exactitud {acc_t:.3f} F1 {f1_t:.3f}"
                   f" | mejor época {int(mejor_epoch) + 1} | {minutos:.0f} min\n"
                   f"{etiqueta}matriz de confusión de estados (test, % por fila):\n"
                   + tra.texto_cm(cm_test, " " * len(etiqueta)), flush=True)
            resultado = ((maximizar, minimizar, metricas_extra), individuo)
            self._registrar(k, resultado, det_val, det_test, det0_val, det0_test, int(mejor_epoch) + 1, minutos)
            return resultado
        # individuos en paralelo: hilos de un mismo proceso, comparten los datos y la base en memoria
        with ThreadPoolExecutor(max_workers=self.n_paralelo) as executor:   # hilos: comparten datos y base en memoria
            results = list(executor.map(runModel, enumerate(population)))
        return results
    def criterio_ordenacion(self,x):
      maximizar, minimizar, _ = x[0]  # x = ((maximizar, minimizar), individuo)
      # Negamos los valores que se deben maximizar (para orden descendente)
      return tuple([-v for v in maximizar] + minimizar)
    def seleccion(self, population):
      """Evalúa la población; los padres son los n_selection mejores de TODAS las generaciones (elitismo).
      Los resultados ya quedaron escritos por individuo (historial.csv y Res_regrs.txt) en _registrar."""
      self.fitnes(population)
      self.mejoresInd = [individuo for _, individuo in self._resultados[:self.n_selection]]
      return population

    # ------------------------------------------------------------------------------ registro
    NOMBRES_GENES = ["pasos", "oculto", "lr", "beta1", "beta2", "weight_decay", "loss", "batch",
                     "smoothl1_beta_propio", "smoothl1_beta"]

    @staticmethod
    def formato_ind(ind):
        """Individuo como lista (como en Res_regrs.txt), con 4 cifras significativas."""
        return "[" + ", ".join(str(v) if isinstance(v, (int, np.integer)) else f"{v:.4g}" for v in ind) + "]"

    def describir(self, ind):
        """Nombre corto del individuo para su registro de TensorBoard (pasos, oculto, lr, batch, pérdida)."""
        oculto, loss = int(ind[2]) * self.multiplo, ("MSE" if ind[7] == 0 else "SmoothL1")
        return f"p{ind[0]}_h{oculto}_lr{ind[3]:.0e}_b{ind[8]}_{loss}"

    def _archivo_res(self):
        es_clasif = len(self.cromosoma) > 7 and self.cromosoma[7][0] == 2
        return os.path.join(self.ruta, ("Res_classf" if es_clasif else "Res_regrs") + ".txt")

    def _registrar(self, k, resultado, det_val, det_test, det0_val, det0_test, epoca, minutos):
        """Una fila por individuo en historial.csv (para los gráficos) y ranking en Res_regrs.txt."""
        (_, _, extra), ind = resultado
        fila = {"generacion": self._gen, "individuo_n": k + 1}
        fila.update({n: v for n, v in zip(["pasos", "horizonte"] + self.NOMBRES_GENES[1:], ind)})
        fila["oculto"] = int(ind[2]) * self.multiplo
        if det_val is not None:
            fila.update({"skill_val": det_val["skill_medio"], "r2_val": det_val["r2_gen_medio"],
                         "skill_test": det_test["skill_medio"], "r2_test": det_test["r2_gen_medio"],
                         "skill_inicial_val": det0_val["skill_medio"] if det0_val else np.nan,
                         "skill_inicial_test": det0_test["skill_medio"] if det0_test else np.nan})
            for h, v in enumerate(det_val["skill_h"]):
                fila[f"skill_val_h{h + 1}"] = v
            for h, v in enumerate(det_test["skill_h"]):
                fila[f"skill_test_h{h + 1}"] = v
            for h, v in enumerate(det_test["r2"].mean(axis=1)):
                fila[f"r2_test_h{h + 1}"] = round(float(v), 5)
        if extra[-1] is not None:
            fila["exactitud_estados_test"], fila["f1_estados_test"] = tra.resumen_cm(extra[-1])
        fila.update({"mejor_epoca": epoca, "minutos": round(minutos, 1), "individuo": str(list(ind))})
        with self._lock_reg:
            os.makedirs(self.ruta, exist_ok=True)
            ruta_h = os.path.join(self.ruta, "historial.csv")
            nueva = pd.DataFrame([fila])
            if os.path.exists(ruta_h):
                cab = pd.read_csv(ruta_h, nrows=0).columns.tolist()
                if cab != nueva.columns.tolist():      # columnas distintas (versión anterior): se reescribe alineado
                    nueva = pd.concat([pd.read_csv(ruta_h), nueva], ignore_index=True)
                    nueva.to_csv(ruta_h, index=False)
                else:
                    nueva.to_csv(ruta_h, mode="a", header=False, index=False)
            else:
                nueva.to_csv(ruta_h, index=False)
            self._resultados.append(resultado)
            self._resultados.sort(key=self.criterio_ordenacion)
            with open(self._archivo_res(), "w") as file:
                for desempeno, individuo in self._resultados[:100]:
                    file.write(f"{desempeno}:{individuo}\n")
            self._evaluados.add(tuple(ind))

    def _referencias(self, model, val, test):
        """Una vez por corrida: skill de persistencia + VAR y de VARSigmoide (sin red) en val y test,
        con los mismos datos y la misma base que los individuos -> referencias.json (líneas de los gráficos)."""
        import json
        ruta = os.path.join(self.ruta, "referencias.json")
        if os.path.exists(ruta):
            return
        idx = list(self.genes_objetivo) if self.genes_objetivo is not None else list(range(val[0].shape[2]))
        y_pasos = val[1].shape[1]
        ref = {}
        model.eval()
        for comp in ("var", "varsig"):
            model.componentes, ref[comp] = comp, {}
            for nombre, (x, y) in (("val", val), ("test", test)):
                with torch.no_grad():
                    pred = torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)]).numpy()
                det = tra._detalle_persistencia(pred, y.numpy(), x[:, -1, idx].numpy())
                ref[comp][nombre] = {"skill": det["skill_medio"], "r2_gen": det["r2_gen_medio"],
                                     "skill_h": det["skill_h"],
                                     "r2_h": [round(float(v), 5) for v in det["r2"].mean(axis=1)],
                                     "skill_gen": [round(float(v), 5) for v in det["skill"].mean(0)]}
        model.componentes = "completo"
        model.train()
        os.makedirs(self.ruta, exist_ok=True)
        with open(ruta, "w") as fh:
            pasos = list(self.pasos_h) if self.pasos_h else list(range(1, y_pasos + 1))
            json.dump({"genes": idx, "pasos_h": pasos, **ref}, fh)
        print(f"referencias (test): VAR {ref['var']['test']['skill']:.4f} | VARSigmoide "
              f"{ref['varsig']['test']['skill']:.4f} -> {ruta}", flush=True)

    def reproduccion(self, population):
        population1 = []
        for i in range(len(population)):
          father1 = random.choice(self.mejoresInd)
          candidatos = [p for p in population if p != father1]
          # si no hay otro individuo distinto (población de 1 o todos iguales) el 2do padre es uno nuevo
          father2 = random.choice(candidatos) if candidatos else self.create_individual()
          #reproduccion multipunto
          igual = True
          while igual:
            notUniform = np.random.randint(1, 5) # 4 maneras de reproducción
            child = []
            if notUniform ==1:
              points = np.random.randint(1,len(self.cromosoma)-1)
              split_points = sorted(np.random.choice(range(1, len(father1)), points, replace=False))
              toggle = True
              for j in range(len(father1)):
                  if j in split_points:
                      toggle = not toggle
                  child.append(father1[j] if toggle else father2[j])
            #reproducción por mutación
            elif notUniform == 2: # los genes ya estan en el rango
              for kg, (gene_p1, gene_p2) in enumerate(zip(father1, father2)):
                notUnifor1 = np.random.randint(0, 3) # mas posibilidad de suavizado en la herencia
                if notUnifor1 == 1:
                  gene = np.random.choice([gene_p1, gene_p2])
                elif kg in self.genes_log and gene_p1 > 0 and gene_p2 > 0:
                  gene = float(np.sqrt(gene_p1 * gene_p2))      # media geométrica
                else:
                  gene = (gene_p1 + gene_p2) / 2
                child.append(gene)  
            #reproducción: nuevo individuo
            elif notUniform == 3:
              num_genes = len(self.cromosoma)
              num_mutations = int(num_genes * np.random.uniform(0.25, 1))  # Número de genes a mutar
              mutation_indices = np.random.choice(range(num_genes), num_mutations, replace=False)
              child = population[i].copy()
              for idx in mutation_indices:
                child[idx] = self.muestrear_gen(idx)
            #reproducción por mutación
            elif notUniform == 4:
              child = self.create_individual()
            child = [int(gene) if isinstance(limits[0], int) else float(gene) for gene, limits in zip(child, self.cromosoma)]

            if population[i] != child and tuple(child) not in self._evaluados:
              population1.append(child)
              igual = False
        return population1
    def evaluar(self, individuos):
      """Entrena una lista FIJA de individuos (reentrenamientos fuera del AG: semillas, validación, memoria, ...). Los ya registrados en
      historial.csv no se repiten, así que si se corta se retoma con el mismo comando."""
      ruta_h = os.path.join(self.ruta, "historial.csv")
      self._resultados, self._evaluados, self._gen = [], set(), 1
      if os.path.exists(ruta_h):
          self._evaluados = {tuple(eval(v)) for v in pd.read_csv(ruta_h)["individuo"]}
      # el gen 10 se normaliza al entrenar (beta 0.500001 si no se usa): comparar sin él
      hechos = {t[:10] for t in self._evaluados}
      pendientes = [list(ind) for ind in individuos if tuple(ind)[:10] not in hechos]
      print(f"{self.ruta}: {len(individuos) - len(pendientes)} ya entrenados, {len(pendientes)} por entrenar", flush=True)
      if pendientes:
          self.fitnes(pendientes)

    def _repuestos(self, gen):
      """Individuos de la generación `gen` cortados sin terminar: los que dejaron su cromosoma en en_curso/*.json
      (se retoman desde su punto de reanudación). Sin repetir ni ya evaluados."""
      cand = []
      for f in sorted(glob.glob(os.path.join(self.ruta, "en_curso", "*.json"))):
          try:
              with open(f) as fh:
                  d = json.load(fh)
          except (OSError, ValueError):
              continue
          if int(d.get("generacion", -1)) == gen:
              cand.append(list(d["individuo"]))
      hechos, repon = {t[:10] for t in self._evaluados}, []
      for i in cand:
          if tuple(i)[:10] not in hechos:
              hechos.add(tuple(i)[:10]); repon.append(i)
      return repon[:self.n_individuals]

    def runAG(self):
      """AG: población inicial (individuos_iniciales + aleatorios), selección elitista sobre todas las
      generaciones y reproducción. Se REANUDA si <ruta>/historial.csv existe (sigue en la generación
      siguiente a la última registrada). Termina en CantPoblacion generaciones o cuando el mejor skill
      val no mejora en `mejora_min` durante `paciencia_ag` generaciones."""
      ruta_h = os.path.join(self.ruta, "historial.csv")
      self._resultados, self._evaluados = [], set()
      if os.path.exists(self._archivo_res()):
          with open(self._archivo_res()) as fh:
              for linea in fh:
                  partes = linea.strip().split(":")
                  if len(partes) == 2:
                      self._resultados.append((eval(partes[0]), eval(partes[1])))
          self._resultados.sort(key=self.criterio_ordenacion)
      if os.path.exists(ruta_h):
          hist = pd.read_csv(ruta_h)
          self._evaluados = {tuple(eval(v)) for v in hist["individuo"]}
          g_ult = int(hist["generacion"].max())
          ultimos = [eval(v) for v in hist.loc[hist["generacion"] == g_ult, "individuo"]]
          faltan = self.n_individuals - len(ultimos)
          self.mejoresInd = [ind for _, ind in self._resultados[:self.n_selection]] or ultimos[:self.n_selection]
          if faltan > 0:      # generación incompleta (se cortó): se completa con los que faltan
              gen_ini, self._k0 = g_ult, len(ultimos)
              # individuos de esta generación cortados por una falla externa: se reponen (mismo cromosoma)
              repon = self._repuestos(g_ult)
              if repon:
                  print(f"{self.tag}se reponen {len(repon)} individuo(s) interrumpidos: {repon}", flush=True)
              if g_ult == 1:
                  pend = [list(i) for i in self.individuos_iniciales if tuple(i)[:10] not in {t[:10] for t in self._evaluados}]
                  poblacion = (pend + self.create_population())[:faltan]
              else:
                  poblacion = self.reproduccion(ultimos + [self.create_individual() for _ in range(faltan)])[:faltan]
              poblacion = (repon + [p for p in poblacion if p not in repon])[:faltan]
          else:
              gen_ini = g_ult + 1
              poblacion = self.reproduccion(ultimos)
              # la generación siguiente se cortó sin registrar a nadie: sus interrumpidos también se reponen
              repon = self._repuestos(g_ult + 1)
              if repon:
                  print(f"{self.tag}se reponen {len(repon)} individuo(s) interrumpidos: {repon}", flush=True)
                  poblacion = (repon + [p for p in poblacion if p not in repon])[:self.n_individuals]
          print(f"{self.tag}reanudando {self.ruta}: {len(hist)} individuos registrados; sigue la generación {gen_ini}"
                f" con {len(poblacion)} individuos; mejor skill val hasta ahora {hist['skill_val'].max():.4f}", flush=True)
      else:
          gen_ini = 1
          poblacion = [list(ind) for ind in self.individuos_iniciales]
          poblacion += self.create_population()[:max(self.n_individuals - len(poblacion), 0)]
      print("fitness = skill val vs persistencia (1 - MSE_modelo/MSE_persistencia, media de genes y pasos): "
            "MAYOR es mejor.\nCada individuo parte de VARSigmoide (época 0) y debe subir; el ranking se imprime al "
            "final de cada generación y está en historial.csv / Res_regrs.txt.", flush=True)
      for g in range(gen_ini, self.CantPoblacion + 1):
        self._gen = g
        print(f"\n===== {self.tag}generación {g} (máx. {self.CantPoblacion}): {len(poblacion)} individuos, "
              f"{self.n_paralelo} a la vez", flush=True)
        poblacion = self.seleccion(poblacion)
        hist = pd.read_csv(ruta_h)
        sin_mejora = self._generaciones_sin_mejora(hist)
        act = hist[hist["generacion"] == g]
        print(f"===== {self.tag}fin generación {g} | mejor {act['skill_val'].max():.4f} | media {act['skill_val'].mean():.4f}"
              f" | mejor global {hist['skill_val'].max():.4f} (gen {int(hist.loc[hist['skill_val'].idxmax(), 'generacion'])})"
              f" | generaciones sin mejora: {sin_mejora}" + (f"/{self.paciencia_ag}" if self.paciencia_ag else ""), flush=True)
        print(self._ranking(hist), flush=True)
        self._k0 = 0
        if self.paciencia_ag and sin_mejora >= self.paciencia_ag:
          print(f"{self.tag}AG detenido: {sin_mejora} generaciones sin mejorar el skill val en {self.mejora_min}", flush=True)
          break
        if g < self.CantPoblacion:
          # la generación COMPLETA (del historial): si se reanudó a medias, `poblacion` solo tiene los que faltaban
          completa = [list(eval(v)) for v in act["individuo"]]
          poblacion = self.reproduccion(completa if len(completa) >= len(poblacion) else poblacion)

    def _ranking(self, hist, n=8):
      """Tabla de los n mejores individuos de todas las generaciones (por skill val)."""
      top = hist.sort_values("skill_val", ascending=False).head(n)
      lin = [f"      {self.tag}RANKING (mejores de {len(hist)} individuos, por skill val):",
             "       #  gen ind  skill_val  skill_test  R2_test  F1_test  época  individuo"]
      for k, (_, r) in enumerate(top.iterrows()):
          f1 = r.get("f1_estados_test", np.nan)
          lin.append(f"      {k + 1:>2}.  g{int(r['generacion']):02d} i{int(r['individuo_n'])}   "
                     f"{r['skill_val']:.4f}     {r['skill_test']:.4f}    {r['r2_test']:.4f}   {f1:.3f}   "
                     f"{int(r['mejor_epoca']):>4}   Ind{self.formato_ind(eval(r['individuo']))}")
      return "\n".join(lin)

    def _generaciones_sin_mejora(self, hist):
      """Generaciones desde la última que subió el mejor skill val global en al menos mejora_min."""
      mejor_gen = hist.groupby("generacion")["skill_val"].max().sort_index()
      record, ultima = -np.inf, mejor_gen.index[0]
      for g, v in mejor_gen.items():
        if v >= record + self.mejora_min:
          record, ultima = v, g
      return int(mejor_gen.index[-1] - ultima)
