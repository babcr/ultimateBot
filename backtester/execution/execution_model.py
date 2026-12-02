from ultimateBot.backtester.orders.order import OrderRequest, OrderSide, OrderType
from ultimateBot.backtester.data.tick import Tick
from datetime import datetime
from dataclasses import dataclass
from typing import Optional
from ultimateBot.backtester.execution.fill import Fill
from ultimateBot.backtester.execution.entry_constraints import entry_stop_rejection

@dataclass(frozen=True)
class ExecutionResult:
   order: OrderRequest
   fill: Fill

@dataclass(frozen=True)
class ExecutionRejection:
   order: OrderRequest
   reason: str

class ExecutionModel:
   def try_execute(self, order: OrderRequest, tick: Tick) -> ExecutionResult | ExecutionRejection | None:

      # Reject ticks that are older than the order creation time
      if tick.timestamp <= order.created_at:
         return None

      if order.eligible_at is not None and tick.timestamp <= order.eligible_at:
         return None

      if order.symbol != tick.symbol:
         return None

      if order.order_type == OrderType.LIMIT:
         result = self._execute_limit(order, tick)
      elif order.order_type == OrderType.STOP:
         result = self._execute_stop(order, tick)
      elif order.order_type == OrderType.MARKET:
         result = self._execute_market(order, tick)
      else:
         return None
      if result is None:
         return None
      # Untriggered pending orders stay pending. A triggered order whose stop
      # is already reached is rejected permanently, before any position exists.
      reason = entry_stop_rejection(is_buy=order.side == OrderSide.BUY,
                                    stop_loss=order.stop_loss, bid=tick.bid, ask=tick.ask)
      return ExecutionRejection(order, reason) if reason else result


   def _execute_limit(self, order: OrderRequest, tick: Tick) -> Optional[ExecutionResult]:
      # Reject if limit price is not set
      assert order.limit_price is not None, "Limit price must be set for limit orders"
      # Reject if limit price is not a positive number
      assert order.limit_price > 0, "Limit price must be a positive number for limit orders"


      if order.side == OrderSide.BUY and tick.ask > order.limit_price:
         return None
      if order.side == OrderSide.SELL and tick.bid < order.limit_price:
         return None
      if order.side == OrderSide.BUY:
         price = min(order.limit_price, tick.ask)
      elif order.side == OrderSide.SELL:
         price = max(order.limit_price, tick.bid)
      else:
         price = None

      if price is None:
         return None

      return ExecutionResult(
         order=order,
         fill=Fill(
         order_id=order.order_id,
         symbol=order.symbol,
         timestamp=tick.timestamp,
         side=order.side,
         quantity=order.quantity,
         price=price
         )
      )


   def _execute_stop(self, order: OrderRequest, tick: Tick) -> Optional[ExecutionResult]:
      if order.side == OrderSide.BUY and tick.ask < order.stop_price:
         return None
      if order.side == OrderSide.SELL and tick.bid > order.stop_price:
         return None
      if order.side == OrderSide.BUY:
         price = tick.ask
      elif order.side == OrderSide.SELL:
         price = tick.bid
      else:
         price = None

      if price is None:
         return None

      return ExecutionResult(
         order=order,
         fill=Fill(
         order_id=order.order_id,
         symbol=order.symbol,
         timestamp=tick.timestamp,
         side=order.side,
         quantity=order.quantity,
         price=price
         )
      )

   def _execute_market(self, order: OrderRequest, tick: Tick) -> Optional[ExecutionResult]:
      if order.side == OrderSide.BUY:
         price = tick.ask
      elif order.side == OrderSide.SELL:
         price = tick.bid
      else:
         price = None

      if price is None:
         return None

      return ExecutionResult(
         order=order,
         fill=Fill(
         order_id=order.order_id,
         symbol=order.symbol,
         timestamp=tick.timestamp,
         side=order.side,
         quantity=order.quantity,
         price=price
         )
      )

   def is_expired(self, order: OrderRequest, now: datetime) -> bool:
      if order.expires_at is None:
         return False
      return now >= order.expires_at
